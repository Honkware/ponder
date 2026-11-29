from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter, board_from_position, normalize_legal_probs
from ponder.schema import EvalPosition, Prediction

HF_REPO = "peargentlabs/otter-chess"
DEFAULT_WEIGHTS_FILENAME = "model.safetensors"
HISTORY_K = 20
INSTALL_HINT = (
    "pip install 'git+https://github.com/PeargentLabs/otter-chess.git#subdirectory=package' "
    "safetensors huggingface-hub torch python-chess"
)


def otter_elo_to_bucket(elo: int) -> int:
    """Map Elo to Otter's 11-bucket index (0..10), matching otter_chess.api.elo_to_bucket."""
    if elo < 1100:
        return 0
    if elo >= 2000:
        return 10
    return 1 + (int(elo) - 1100) // 100


def otter_time_control_to_bucket(tc_base: int, tc_inc: int) -> int:
    """Map (base, inc) to Otter's 5-bucket time-control index (0..4)."""
    if tc_base <= 0:
        return 4
    effective = int(tc_base) + 40 * int(tc_inc)
    if effective < 60:
        return 0
    if effective < 180:
        return 1
    if effective < 600:
        return 2
    if effective < 1800:
        return 3
    return 4


def otter_clock_fraction(clock_s: float | None, tc_base: int) -> float:
    """Compute remaining clock fraction in [0, 1], defaulting to 0.5 when unknown."""
    if clock_s is None or tc_base <= 0:
        return 0.5
    return min(1.0, max(0.0, float(clock_s) / float(tc_base)))


def otter_mirror_square(square: str) -> str:
    return f"{square[0]}{9 - int(square[1])}"


def otter_mirror_move(move_uci: str) -> str:
    return f"{otter_mirror_square(move_uci[:2])}{otter_mirror_square(move_uci[2:4])}{move_uci[4:]}"


def otter_canonicalize_history(
    moves_prefix: Sequence[str],
    *,
    history_k: int = HISTORY_K,
) -> list[str]:
    """Canonicalize prior UCI moves from each mover's POV and keep the last history_k moves."""
    board = chess.Board()
    canonical: list[str] = []
    for uci in moves_prefix:
        mover = board.turn
        board.push_uci(uci)
        canonical.append(otter_mirror_move(uci) if mover == chess.BLACK else uci)
    return canonical[-history_k:]


def prepare_otter_inputs(
    pos: EvalPosition,
    *,
    history_k: int = HISTORY_K,
) -> dict[str, Any]:
    """Build verified OtterModel inputs from an EvalPosition."""
    tc_str = f"{int(pos.tc_base)}+{int(pos.tc_inc)}" if pos.tc_base > 0 else "600+0"
    clk_frac = otter_clock_fraction(pos.self_clock_before, pos.tc_base)
    return {
        "fen": pos.fen,
        "player_elo": int(pos.self_elo),
        "opponent_elo": int(pos.opp_elo),
        "history_moves": list(pos.moves_prefix),
        "time_control": tc_str,
        "clock_fraction": clk_frac,
        "active_elo_bucket": otter_elo_to_bucket(pos.self_elo),
        "opponent_elo_bucket": otter_elo_to_bucket(pos.opp_elo),
        "tc_bucket": otter_time_control_to_bucket(pos.tc_base, pos.tc_inc),
        "canonical_history": otter_canonicalize_history(pos.moves_prefix, history_k=history_k),
    }


class OtterAdapter(BaseAdapter):
    """Adapter for PeargentLabs/otter-chess (peargentlabs/otter-chess)."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        repo_id: str = HF_REPO,
        weights_filename: str = DEFAULT_WEIGHTS_FILENAME,
        device: str = "cuda",
        history_k: int = HISTORY_K,
        batch_size: int = 256,
        token: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.repo_id = repo_id
        self.weights_filename = weights_filename
        self.device = device
        self.history_k = int(history_k)
        self.batch_size = int(batch_size)
        self.token = token
        self._model = model
        self.name = "otter"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from otter_chess import OtterModel

        ckpt = self.checkpoint_path
        if ckpt is None:
            from huggingface_hub import hf_hub_download

            ckpt = str(
                hf_hub_download(
                    repo_id=self.repo_id,
                    filename=self.weights_filename,
                    token=self.token,
                )
            )
        self._model = OtterModel(
            checkpoint_path=ckpt,
            device=self.device,
            history_k=self.history_k,
        )
        return self._model

    def _predict_chunk_batched(
        self,
        otter_model: Any,
        chunk: list[EvalPosition],
    ) -> list[Prediction]:
        import fastchess
        import torch
        from otter_chess.api import encode_history, get_legal_move_mask

        boards: list[chess.Board] = []
        board_tensors: list[torch.Tensor] = []
        hist_ids_list: list[torch.Tensor] = []
        hist_mask_list: list[torch.Tensor] = []
        active_elos: list[int] = []
        opp_elos: list[int] = []
        tc_buckets: list[int] = []
        clocks: list[list[float]] = []
        legal_masks: list[torch.Tensor] = []
        turns: list[int] = []

        for pos in chunk:
            inp = prepare_otter_inputs(pos, history_k=self.history_k)
            boards.append(board_from_position(pos))
            fboard = fastchess.Board(inp["fen"])
            turns.append(fboard.turn)
            board_tensors.append(torch.from_numpy(fboard.to_tensor(canonical=True)))
            h_ids, h_mask = encode_history(
                inp["canonical_history"],
                otter_model.history_to_id,
                self.history_k,
            )
            hist_ids_list.append(h_ids)
            hist_mask_list.append(h_mask)
            active_elos.append(inp["active_elo_bucket"])
            opp_elos.append(inp["opponent_elo_bucket"])
            tc_buckets.append(inp["tc_bucket"])
            clocks.append([inp["clock_fraction"], 0.0])
            legal_masks.append(get_legal_move_mask(fboard, otter_model.policy_to_id))

        dev = otter_model.device
        b_t = torch.stack(board_tensors, dim=0).to(dev)
        h_ids_t = torch.stack(hist_ids_list, dim=0).to(dev)
        h_mask_t = torch.stack(hist_mask_list, dim=0).to(dev)
        a_elo_t = torch.tensor(active_elos, dtype=torch.long, device=dev)
        o_elo_t = torch.tensor(opp_elos, dtype=torch.long, device=dev)
        tc_t = torch.tensor(tc_buckets, dtype=torch.long, device=dev)
        clk_t = torch.tensor(clocks, dtype=torch.float32, device=dev)
        lm_t = torch.stack(legal_masks, dim=0).to(dev)

        with torch.no_grad():
            policy_logits, _aux_logits, _value_pred = otter_model.model(
                b_t, h_ids_t, h_mask_t, a_elo_t, o_elo_t, tc_t, clk_t
            )
            masked = policy_logits.float().masked_fill(~lm_t, float("-inf"))
            probs = torch.softmax(masked, dim=-1).cpu().numpy()

        out: list[Prediction] = []
        id_to_move = otter_model.id_to_move
        for i, board in enumerate(boards):
            if not any(board.legal_moves):
                out.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            row_probs = probs[i]
            nz_indices = np.flatnonzero(row_probs > 0.0)
            raw_map: dict[str, float] = {}
            is_black = turns[i] == fastchess.BLACK
            for idx in nz_indices.tolist():
                canon_uci = id_to_move[idx]
                real_uci = otter_mirror_move(canon_uci) if is_black else canon_uci
                raw_map[real_uci] = float(row_probs[idx])
            out.append(
                Prediction(
                    move_probs=normalize_legal_probs(board, raw_map),
                    wdl=None,
                    think_s=None,
                    resign_prob=None,
                )
            )
        return out

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        otter_model = self._ensure_model()
        can_batch = all(
            hasattr(otter_model, attr)
            for attr in ("model", "policy_to_id", "history_to_id", "id_to_move", "device")
        )
        if can_batch:
            out: list[Prediction] = []
            for start in range(0, len(positions), self.batch_size):
                out.extend(self._predict_chunk_batched(otter_model, positions[start : start + self.batch_size]))
            return out

        out = []
        for pos in positions:
            board = board_from_position(pos)
            if not any(board.legal_moves):
                out.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            inp = prepare_otter_inputs(pos, history_k=self.history_k)
            res = otter_model.predict(
                fen=inp["fen"],
                player_elo=inp["player_elo"],
                opponent_elo=inp["opponent_elo"],
                history_moves=inp["history_moves"],
                time_control=inp["time_control"],
                clock_fraction=inp["clock_fraction"],
                top_k=256,
            )
            raw = {item["move"]: float(item["probability"]) for item in res.get("moves", ())}
            out.append(
                Prediction(
                    move_probs=normalize_legal_probs(board, raw),
                    wdl=None,
                    think_s=None,
                    resign_prob=None,
                )
            )
        return out
