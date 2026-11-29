from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter, board_from_position, normalize_legal_probs
from ponder.schema import EvalPosition, Prediction

HF_REPO = "UofTCSSLab/Maia3-79M"
HISTORY_LEN = 8
INSTALL_HINT = "pip install git+https://github.com/CSSLab/maia3.git huggingface-hub torch python-chess"

PIECE_MAP = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    target: int
    dial: int
    temp: float
    method: str = "calibrated"


# Measured dial + temperature table from levelrl/maia_calibrate/maia3_79m.json
DEFAULT_MAIA3_79M_CALIBRATION: tuple[CalibrationRow, ...] = (
    CalibrationRow(600, 600, 1.232, "temperature"),
    CalibrationRow(700, 610, 1.087, "repair"),
    CalibrationRow(800, 650, 1.04, "repair"),
    CalibrationRow(900, 840, 1.071, "repair"),
    CalibrationRow(1000, 740, 1.0, "remap"),
    CalibrationRow(1100, 1100, 1.297, "temperature"),
    CalibrationRow(1200, 990, 1.0, "remap"),
    CalibrationRow(1300, 1300, 1.177, "temperature"),
    CalibrationRow(1400, 1250, 1.0, "remap"),
    CalibrationRow(1500, 1520, 1.0, "remap"),
    CalibrationRow(1600, 1600, 1.0, "remap"),
    CalibrationRow(1700, 1700, 0.996, "temperature"),
    CalibrationRow(1800, 1910, 1.0, "remap"),
    CalibrationRow(1900, 2010, 0.895, "combined"),
    CalibrationRow(2000, 2130, 0.876, "combined"),
    CalibrationRow(2100, 2600, 1.0, "remap"),
    CalibrationRow(2200, 2400, 0.763, "combined"),
    CalibrationRow(2300, 2300, 0.344, "temperature"),
    CalibrationRow(2400, 2460, 0.51, "repair"),
    CalibrationRow(2500, 2500, 0.1, "temperature"),
    CalibrationRow(2600, 2600, 0.1, "temperature"),
)


def load_calibration_table(path: str | Path) -> tuple[CalibrationRow, ...]:
    """Load a maia_calibrate JSON table (reading 'settings' or 'validated' entries)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_rows = data.get("settings") or data.get("validated")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"calibration file {path} must contain a non-empty 'settings' or 'validated' list")
    rows = [
        CalibrationRow(
            target=int(row["target"]),
            dial=int(row["dial"]),
            temp=float(row["temp"]),
            method=str(row.get("method", "calibrated")),
        )
        for row in raw_rows
    ]
    rows.sort(key=lambda r: r.target)
    return tuple(rows)


def lookup_calibration(
    target_elo: int,
    table: Sequence[CalibrationRow] = DEFAULT_MAIA3_79M_CALIBRATION,
) -> CalibrationRow:
    """Return the exact or nearest measured dial/temperature setting (no interpolation)."""
    if not table:
        raise ValueError("calibration table must not be empty")
    return min(table, key=lambda row: (abs(row.target - target_elo), row.target))


def mirror_square(square: str) -> str:
    return f"{square[0]}{9 - int(square[1])}"


def mirror_move(move_uci: str) -> str:
    return f"{mirror_square(move_uci[:2])}{mirror_square(move_uci[2:4])}{move_uci[4:]}"


def get_all_possible_moves() -> list[str]:
    """Exact 4352-move Maia-3 vocabulary (4096 from-to + 256 rank-7-to-8 promotions)."""
    all_moves: list[str] = []
    for rank in range(8):
        for file_idx in range(8):
            from_sq = chess.square(file_idx, rank)
            from_name = chess.square_name(from_sq)
            for to_rank in range(8):
                for to_file in range(8):
                    to_sq = chess.square(to_file, to_rank)
                    all_moves.append(from_name + chess.square_name(to_sq))
    for file_from in "abcdefgh":
        for file_to in "abcdefgh":
            for piece in ("q", "r", "b", "n"):
                all_moves.append(f"{file_from}7{file_to}8{piece}")
    return all_moves


def tokenize_board_np(board: chess.Board) -> np.ndarray:
    """Encode a board into Maia-3's (64, 12) side-to-move one-hot float32 tensor."""
    tokens = np.zeros((64, 12), dtype=np.float32)
    view = board.mirror() if board.turn == chess.BLACK else board
    for square in chess.SQUARES:
        piece = view.piece_at(square)
        if piece is not None:
            mapped = PIECE_MAP[piece.piece_type]
            idx = mapped + (6 if piece.color == chess.BLACK else 0) - 1
            tokens[square, idx] = 1.0
    return tokens


def build_maia3_history_tokens(
    pos: EvalPosition,
    *,
    history_len: int = HISTORY_LEN,
) -> tuple[chess.Board, np.ndarray]:
    """Build (final_board, tokens) of shape (64, 12 * history_len + 1) matching maia3.dataset."""
    hist: deque[np.ndarray] = deque(maxlen=history_len)
    if pos.moves_prefix:
        board = chess.Board()
        hist.append(tokenize_board_np(board))
        for uci in pos.moves_prefix:
            board.push_uci(uci)
            hist.append(tokenize_board_np(board))
    else:
        board = chess.Board(pos.fen)
        hist.append(tokenize_board_np(board))

    frames = list(hist)
    if len(frames) < history_len:
        pad = [frames[0]] * (history_len - len(frames))
        frames = pad + frames

    hist_tokens = np.concatenate(frames, axis=1)  # (64, 12 * history_len)
    # Match maia3/dataset.py get_historical_tokens when include_time_info=False
    ponder_col = np.zeros((64, 1), dtype=np.float32)
    tokens = np.concatenate([hist_tokens, ponder_col], axis=1)
    return board, tokens


def resolve_maia3_elos_and_temp(
    pos: EvalPosition,
    mode: str,
    table: Sequence[CalibrationRow] = DEFAULT_MAIA3_79M_CALIBRATION,
) -> tuple[int, int, float]:
    """Return (self_elo, oppo_elo, temperature) for raw or calibrated dial+temp mode."""
    norm = _normalize_mode(mode)
    if norm == "raw":
        return int(pos.self_elo), int(pos.opp_elo), 1.0
    row = lookup_calibration(int(pos.self_elo), table)
    # Per maia_calibrate: pass calibrated dial for both self and opponent and sample at temp.
    return row.dial, row.dial, row.temp


def decode_maia3_outputs(
    board: chess.Board,
    move_logits: np.ndarray,
    value_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    all_moves_dict: Mapping[str, int],
) -> Prediction:
    """Decode Maia-3 move logits (4352,) and value logits (3,) [loss, draw, win] to Prediction."""
    legal = list(board.legal_moves)
    if not legal:
        return Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None)

    uci_list: list[str] = []
    scores: list[float] = []
    for mv in legal:
        uci = mv.uci()
        canon = uci if board.turn == chess.WHITE else mirror_move(uci)
        idx = all_moves_dict.get(canon)
        if idx is not None:
            uci_list.append(uci)
            scores.append(float(move_logits[idx]))

    logits_arr = np.array(scores, dtype=np.float64)
    if temperature <= 0.0:
        probs_arr = np.zeros_like(logits_arr)
        probs_arr[int(np.argmax(logits_arr))] = 1.0
    else:
        scaled = logits_arr / float(temperature)
        scaled -= scaled.max()
        exp_s = np.exp(scaled)
        probs_arr = exp_s / exp_s.sum()

    raw_probs = {uci: float(p) for uci, p in zip(uci_list, probs_arr)}
    move_probs = normalize_legal_probs(board, raw_probs)

    # Upstream maia3/uci.py: value logits are [loss, draw, win] for side to move.
    v = np.asarray(value_logits, dtype=np.float64)
    v = v - v.max()
    vp = np.exp(v)
    vp /= vp.sum()
    loss_p, draw_p, win_p = float(vp[0]), float(vp[1]), float(vp[2])

    return Prediction(
        move_probs=move_probs,
        wdl=(win_p, draw_p, loss_p),
        think_s=None,
        resign_prob=None,
    )


def _normalize_mode(mode: str) -> str:
    key = mode.strip().lower()
    if key == "raw":
        return "raw"
    if key in {"calibrated", "calibrated_dial_temp"}:
        return "calibrated"
    raise ValueError(f"unsupported Maia-3 mode {mode!r}; expected 'raw' or 'calibrated'")


class Maia3Adapter(BaseAdapter):
    """Batched adapter for CSSLab/maia3 checkpoints (raw and calibrated dial+temp modes)."""

    def __init__(
        self,
        *,
        model_name: str = "maia3-79m",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        mode: str = "raw",
        calibration_path: str | Path | None = None,
        use_amp: bool = True,
        batch_size: int = 256,
        token: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.device = device
        self.mode = _normalize_mode(mode)
        self.use_amp = bool(use_amp)
        self.batch_size = int(batch_size)
        self.token = token
        self._model = model
        self._calibration = (
            load_calibration_table(calibration_path)
            if calibration_path is not None
            else DEFAULT_MAIA3_79M_CALIBRATION
        )
        self._all_moves = get_all_possible_moves()
        self._all_moves_dict = {m: i for i, m in enumerate(self._all_moves)}
        suffix = "_calibrated" if self.mode == "calibrated" else ""
        self.name = f"{model_name.replace('-', '_')}{suffix}"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from types import SimpleNamespace

        import torch
        from maia3.model_registry import resolve_checkpoint_path, resolve_model_spec
        from maia3.models import MAIA3Model

        spec = resolve_model_spec(self.model_name)
        ckpt_path = self.checkpoint_path or str(resolve_checkpoint_path(spec, token=self.token))
        cfg = SimpleNamespace(**spec.config)
        model = MAIA3Model(cfg).to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        renamed = {k.replace("smolgen", "gab"): v for k, v in state_dict.items()}
        model.load_state_dict(renamed, strict=False)
        model.eval()
        self._model = model
        return self._model

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        import torch

        model = self._ensure_model()
        out: list[Prediction] = []
        use_cuda_amp = self.use_amp and str(self.device).startswith("cuda")

        for start in range(0, len(positions), self.batch_size):
            chunk = positions[start : start + self.batch_size]
            boards: list[chess.Board] = []
            token_arrays: list[np.ndarray] = []
            self_elos: list[int] = []
            oppo_elos: list[int] = []
            temps: list[float] = []

            for pos in chunk:
                board, tok = build_maia3_history_tokens(pos, history_len=HISTORY_LEN)
                s_elo, o_elo, temp = resolve_maia3_elos_and_temp(pos, self.mode, self._calibration)
                boards.append(board)
                token_arrays.append(tok)
                self_elos.append(s_elo)
                oppo_elos.append(o_elo)
                temps.append(temp)

            tokens_t = torch.from_numpy(np.stack(token_arrays, axis=0)).to(self.device)
            self_t = torch.tensor(self_elos, dtype=torch.long, device=self.device)
            oppo_t = torch.tensor(oppo_elos, dtype=torch.long, device=self.device)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                    logits_move, logits_value, _ = model(tokens_t, self_t, oppo_t)

            move_np = logits_move.float().cpu().numpy()
            val_np = logits_value.float().cpu().numpy()
            for i, board in enumerate(boards):
                out.append(
                    decode_maia3_outputs(
                        board,
                        move_np[i],
                        val_np[i],
                        temperature=temps[i],
                        all_moves_dict=self._all_moves_dict,
                    )
                )
        return out
