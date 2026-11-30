from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter, normalize_legal_probs
from ponder.schema import EvalPosition, Prediction

HF_REPO = "holymolyyy/temporal-chess-model"
HISTORY_LEN = 8
NUM_SQUARES = 64
NUM_POLICY_OUTPUTS = 4096
TIME_SECOND_CAP = 120
NUM_TIME_BINS = TIME_SECOND_CAP + 1  # 121 linear 1-second bins (0..120)
INSTALL_HINT = "pip install onnxruntime-gpu huggingface-hub numpy python-chess"

CHECKPOINT_STEMS: dict[str, str] = {
    "marvin_79m_cond_1650k": "weights/marvin_79m_cond_1650k",
    "marvin_23m_cond_1700k": "weights/marvin_23m_cond_1700k",
    "marvin_79m_cond_1M": "weights/marvin_79m_cond_1M",
    "marvin_23m_cond_1M": "weights/marvin_23m_cond_1M",
    "marvin_23m_blind_1M": "weights/marvin_23m_blind_1M",
}

INPUT_NAMES = (
    "board_history",
    "time_history",
    "rep_flags",
    "castling",
    "ep_mask",
    "scalars",
    "legal_mask",
)

OUTPUT_NAMES = (
    "move_logits",
    "wdl_logits",
    "resign_logit",
    "flag_logit",
    "time_baseline",
    "time_from_logits",
    "time_to_logits",
    "promo_logits",
)

PIECE_MAP = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}

PROMO_INDEX = {
    chess.QUEEN: 0,
    chess.ROOK: 1,
    chess.BISHOP: 2,
    chess.KNIGHT: 3,
}


def canonicalize_board(board: chess.Board) -> chess.Board:
    return board if board.turn == chess.WHITE else board.mirror()


def encode_board_tokens(board: chess.Board) -> list[int]:
    tokens = [0] * NUM_SQUARES
    for sq in range(NUM_SQUARES):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        val = PIECE_MAP[piece.piece_type]
        tokens[sq] = val if piece.color == chess.WHITE else val + 6
    return tokens


def _repetition_flags(history_newest_first: list[chess.Board], history_len: int = HISTORY_LEN) -> list[int]:
    seen: dict[str, int] = {}
    flags: list[int] = []
    for b in history_newest_first:
        key = b.board_fen()
        seen[key] = seen.get(key, 0) + 1
        flags.append(1 if seen[key] >= 2 else 0)
    while len(flags) < history_len:
        flags.insert(0, 0)
    return flags[:history_len]


def build_temporal_history(
    pos: EvalPosition,
    *,
    history_len: int = HISTORY_LEN,
) -> tuple[chess.Board, np.ndarray, np.ndarray]:
    """Build (final_board, board_history[8, 64] newest-first, rep_flags[8]) matching inference/encoding.py."""
    hist: deque[list[int]] = deque(maxlen=history_len)
    raw: deque[chess.Board] = deque(maxlen=history_len)

    if pos.moves_prefix:
        board = chess.Board()
        canon = canonicalize_board(board)
        hist.appendleft(encode_board_tokens(canon))
        raw.appendleft(canon.copy(stack=False))
        for uci in pos.moves_prefix:
            board.push_uci(uci)
            canon = canonicalize_board(board)
            hist.appendleft(encode_board_tokens(canon))
            raw.appendleft(canon.copy(stack=False))
    else:
        board = chess.Board(pos.fen)
        canon = canonicalize_board(board)
        hist.appendleft(encode_board_tokens(canon))
        raw.appendleft(canon.copy(stack=False))

    board_history = list(hist)
    while len(board_history) < history_len:
        board_history.append([0] * NUM_SQUARES)
    board_history = board_history[:history_len]
    rep = _repetition_flags(list(raw), history_len=history_len)
    return (
        board,
        np.asarray(board_history, dtype=np.int64),
        np.asarray(rep, dtype=np.float32),
    )


def format_temporal_time_history(
    think_prefix: tuple[float, ...] | list[float],
    *,
    history_len: int = HISTORY_LEN,
) -> np.ndarray:
    """Format last 8 move think times in raw seconds, newest-first, matching inference/uci_engine.py."""
    recent = [max(0.0, float(t)) for t in think_prefix[-history_len:]]
    newest_first = list(reversed(recent))
    while len(newest_first) < history_len:
        newest_first.append(0.0)
    return np.asarray(newest_first[:history_len], dtype=np.float32)


def encode_temporal_position(pos: EvalPosition) -> tuple[chess.Board, dict[str, np.ndarray]]:
    """Build single-position unbatched feature arrays matching Prof-it/temporal-chess-model."""
    board, board_history, rep_flags = build_temporal_history(pos, history_len=HISTORY_LEN)
    canonical = canonicalize_board(board)

    legal_mask = np.zeros(NUM_POLICY_OUTPUTS, dtype=np.bool_)
    for mv in canonical.legal_moves:
        legal_mask[mv.from_square * 64 + mv.to_square] = True

    tc_base = float(pos.tc_base) if pos.tc_base > 0 else 0.0
    tc_inc = float(pos.tc_inc)
    active_clk = float(pos.self_clock_before) if pos.self_clock_before is not None else tc_base
    opp_clk = float(pos.opp_clock_before) if pos.opp_clock_before is not None else tc_base
    if tc_base > 0.0:
        active_clk = min(active_clk, tc_base)
        opp_clk = min(opp_clk, tc_base)
    active_clk = max(0.0, active_clk)
    opp_clk = max(0.0, opp_clk)
    base_time_s = tc_base if tc_base > 0.0 else max(0.0, active_clk + 40.0 * tc_inc)

    # Exact 9-scalar layout verified against inference/encoding.py:
    # 0 active_elo_norm, 1 opp_elo_norm, 2 ply_norm,
    # 3 active_clock_s, 4 opp_clock_s, 5 active_inc_s, 6 opp_inc_s,
    # 7 halfmove_clock_norm, 8 base_time_s
    ply_val = board.fullmove_number * 2 - (0 if board.turn == chess.WHITE else 1)
    scalars = np.array(
        [
            (float(pos.self_elo) - 1900.0) / 700.0,
            (float(pos.opp_elo) - 1900.0) / 700.0,
            float(ply_val) / 100.0,
            active_clk,
            opp_clk,
            tc_inc,
            tc_inc,
            float(board.halfmove_clock) / 100.0,
            base_time_s,
        ],
        dtype=np.float32,
    )

    # Castling and en-passant are encoded from the ACTUAL (non-canonical) board per encoding.py.
    castling = np.array(
        [
            int(board.has_kingside_castling_rights(chess.WHITE)),
            int(board.has_queenside_castling_rights(chess.WHITE)),
            int(board.has_kingside_castling_rights(chess.BLACK)),
            int(board.has_queenside_castling_rights(chess.BLACK)),
        ],
        dtype=np.float32,
    )
    ep_mask = np.zeros(NUM_SQUARES, dtype=np.float32)
    if board.ep_square is not None:
        ep_mask[int(board.ep_square)] = 1.0

    feats = {
        "board_history": board_history,
        "time_history": format_temporal_time_history(pos.think_prefix, history_len=HISTORY_LEN),
        "rep_flags": rep_flags,
        "castling": castling,
        "ep_mask": ep_mask,
        "scalars": scalars,
        "legal_mask": legal_mask,
    }
    return board, feats


def collate_temporal_batch(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.stack([item[name] for item in items], axis=0) for name in INPUT_NAMES}


def _softmax(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(arr)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _canonical_to_real_move(mv: chess.Move, real_turn: chess.Color) -> chess.Move:
    if real_turn == chess.WHITE:
        return mv
    return chess.Move(mv.from_square ^ 56, mv.to_square ^ 56, promotion=mv.promotion)


def temporal_move_think_s(
    time_baseline: np.ndarray,
    time_from_logits: np.ndarray,
    time_to_logits: np.ndarray,
    from_sq_canon: int,
    to_sq_canon: int,
) -> float:
    """Expected think time in seconds from the 121-bin move-conditional time head."""
    logits = (
        np.asarray(time_baseline, dtype=np.float64)
        + np.asarray(time_from_logits[from_sq_canon], dtype=np.float64)
        + np.asarray(time_to_logits[to_sq_canon], dtype=np.float64)
    )
    probs = _softmax(logits)
    bins = np.arange(probs.shape[-1], dtype=np.float64)
    return float(np.dot(probs, bins))


def decode_temporal_outputs(
    board: chess.Board,
    move_logits: np.ndarray,
    wdl_logits: np.ndarray,
    resign_logit: float,
    time_baseline: np.ndarray,
    time_from_logits: np.ndarray,
    time_to_logits: np.ndarray,
    promo_logits: np.ndarray,
    *,
    has_time_head: bool = True,
) -> Prediction:
    """Decode one Temporal Chess Model 8-tuple row into a canonical Prediction."""
    canonical = canonicalize_board(board)
    legal_canon = list(canonical.legal_moves)
    if not legal_canon:
        return Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None)

    promo_probs = _softmax(np.asarray(promo_logits, dtype=np.float64))  # (8, 4)
    scores = np.empty(len(legal_canon), dtype=np.float64)
    real_ucis: list[str] = []
    for i, mv in enumerate(legal_canon):
        score = float(move_logits[mv.from_square * 64 + mv.to_square])
        if mv.promotion is not None and 56 <= mv.to_square <= 63:
            p_idx = PROMO_INDEX[mv.promotion]
            score += math.log(max(1e-12, float(promo_probs[mv.to_square - 56, p_idx])))
        scores[i] = score
        real_ucis.append(_canonical_to_real_move(mv, board.turn).uci())

    probs = _softmax(scores)
    move_probs = normalize_legal_probs(
        board,
        {uci: float(p) for uci, p in zip(real_ucis, probs)},
    )

    # WDL logits are [loss, draw, win] for side to move (verified in evaluation/metrics.py).
    wdl_p = _softmax(np.asarray(wdl_logits, dtype=np.float64))
    wdl = (float(wdl_p[2]), float(wdl_p[1]), float(wdl_p[0]))

    r_clamped = min(max(float(resign_logit), -50.0), 50.0)
    resign_p = 1.0 / (1.0 + math.exp(-r_clamped))

    # Policy-weighted mixture expectation over legal moves (leak-free position-level think_s).
    think_s: float | None = None
    if has_time_head:
        from_sqs = np.fromiter((mv.from_square for mv in legal_canon), dtype=np.intp, count=len(legal_canon))
        to_sqs = np.fromiter((mv.to_square for mv in legal_canon), dtype=np.intp, count=len(legal_canon))
        t_logits = (
            np.asarray(time_baseline, dtype=np.float64)[None, :]
            + np.asarray(time_from_logits, dtype=np.float64)[from_sqs]
            + np.asarray(time_to_logits, dtype=np.float64)[to_sqs]
        )
        t_probs = _softmax(t_logits)
        bins = np.arange(t_probs.shape[-1], dtype=np.float64)
        move_thinks = t_probs @ bins
        think_s = float(np.dot(probs, move_thinks))

    return Prediction(
        move_probs=move_probs,
        wdl=wdl,
        think_s=think_s,
        resign_prob=resign_p,
    )


class TemporalAdapter(BaseAdapter):
    """Adapter for holymolyyy/temporal-chess-model (marvin_79m_cond_1650k / marvin_23m_cond_1700k)."""

    def __init__(
        self,
        *,
        checkpoint: str = "marvin_79m_cond_1650k",
        repo_id: str = HF_REPO,
        weights_path: str | Path | None = None,
        backend: str = "onnx",
        device: str = "cuda",
        batch_size: int = 256,
        token: str | None = None,
        runner: Any | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.repo_id = repo_id
        self.weights_path = None if weights_path is None else str(weights_path)
        self.backend = backend.strip().lower()
        if self.backend not in {"onnx", "torch"}:
            raise ValueError(f"unsupported Temporal backend {backend!r}; expected 'onnx' or 'torch'")
        self.device = device
        self.batch_size = int(batch_size)
        self.token = token
        self.has_time_head = "blind" not in checkpoint.lower()
        self._runner = runner
        self.name = f"temporal_{checkpoint}"

    def _resolve_weights_path(self) -> str:
        if self.weights_path is not None:
            return self.weights_path
        from huggingface_hub import hf_hub_download

        stem = CHECKPOINT_STEMS.get(self.checkpoint, f"weights/{self.checkpoint}")
        ext = ".onnx" if self.backend == "onnx" else ".pt"
        filename = stem if stem.endswith((".onnx", ".pt")) else f"{stem}{ext}"
        return str(hf_hub_download(repo_id=self.repo_id, filename=filename, token=self.token))

    def _ensure_runner(self) -> Any:
        if self._runner is not None:
            return self._runner
        path = self._resolve_weights_path()
        if self.backend == "onnx":
            import onnxruntime as ort

            dev = str(self.device).split(":")[0]
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if dev == "cuda" else ["CPUExecutionProvider"]
            session = ort.InferenceSession(path, providers=providers)
            input_meta = {inp.name: inp.type for inp in session.get_inputs()}
            out_names = [o.name for o in session.get_outputs()]

            onnx_to_np = {
                "tensor(float)": np.float32,
                "tensor(int64)": np.int64,
                "tensor(bool)": np.bool_,
                "tensor(float16)": np.float16,
                "tensor(double)": np.float64,
                "tensor(int32)": np.int32,
            }

            def _run_onnx(batch: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
                feed: dict[str, np.ndarray] = {}
                for name in INPUT_NAMES:
                    arr = np.asarray(batch[name])
                    target_np = onnx_to_np.get(input_meta.get(name, ""))
                    if target_np is not None and arr.dtype != target_np:
                        arr = arr.astype(target_np)
                    feed[name] = arr
                return tuple(session.run(out_names, feed))

            self._runner = _run_onnx
            return self._runner

        from evaluation.backends import TorchBackend

        torch_backend = TorchBackend(path, device=self.device, config_name=self.checkpoint)
        self.has_time_head = bool(torch_backend.has_time_head)
        self._runner = lambda batch: torch_backend(batch, return_promo=True)
        return self._runner

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        runner = self._ensure_runner()
        out: list[Prediction] = []

        for start in range(0, len(positions), self.batch_size):
            chunk = positions[start : start + self.batch_size]
            boards: list[chess.Board] = []
            encoded: list[dict[str, np.ndarray]] = []
            for pos in chunk:
                board, feats = encode_temporal_position(pos)
                boards.append(board)
                encoded.append(feats)

            batch = collate_temporal_batch(encoded)
            outputs = runner(batch)
            (
                move_logits,
                wdl_logits,
                resign_logit,
                _flag_logit,
                time_baseline,
                time_from_logits,
                time_to_logits,
                promo_logits,
            ) = outputs

            resign_flat = np.asarray(resign_logit, dtype=np.float64).reshape(-1)
            for i, board in enumerate(boards):
                out.append(
                    decode_temporal_outputs(
                        board,
                        move_logits[i],
                        wdl_logits[i],
                        float(resign_flat[i]),
                        time_baseline[i],
                        time_from_logits[i],
                        time_to_logits[i],
                        promo_logits[i],
                        has_time_head=self.has_time_head,
                    )
                )
        return out
