from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import chess

from ponder.schema import EvalPosition, Prediction


@runtime_checkable
class ModelAdapter(Protocol):
    name: str

    def predict(self, pos: EvalPosition) -> Prediction: ...

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]: ...

    def score_game(self, positions: list[EvalPosition]) -> list[Prediction]: ...


class BaseAdapter:
    """Shared defaults for baseline adapters."""

    name: str = "base"

    def predict(self, pos: EvalPosition) -> Prediction:
        return self.predict_batch([pos])[0]

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        raise NotImplementedError

    def score_game(self, positions: list[EvalPosition]) -> list[Prediction]:
        return self.predict_batch(positions)

    def close(self) -> None:
        return None


def normalize_legal_probs(
    board: chess.Board,
    raw_probs: Mapping[str, float],
) -> dict[str, float]:
    """Mask raw move probabilities to legal moves and normalize to unit sum."""
    legal = [mv.uci() for mv in board.legal_moves]
    if not legal:
        return {}

    weights: list[tuple[str, float]] = []
    total = 0.0
    for uci in legal:
        val = float(raw_probs.get(uci, 0.0))
        if not math.isfinite(val) or val < 0.0:
            val = 0.0
        weights.append((uci, val))
        total += val

    if total <= 0.0:
        uniform = 1.0 / len(legal)
        ordered = sorted(legal)
        return {uci: uniform for uci in ordered}

    normalized = [(uci, val / total) for uci, val in weights]
    normalized.sort(key=lambda item: (-item[1], item[0]))
    return {uci: prob for uci, prob in normalized}


def board_from_position(pos: EvalPosition) -> chess.Board:
    """Reconstruct a chess.Board preserving move_stack when moves_prefix is present."""
    if pos.moves_prefix:
        board = chess.Board()
        for uci in pos.moves_prefix:
            board.push_uci(uci)
        return board
    return chess.Board(pos.fen)


def white_black_elos(pos: EvalPosition, white_to_move: bool) -> tuple[int, int]:
    """Convert side-to-move (self_elo, opp_elo) into (white_elo, black_elo)."""
    if white_to_move:
        return int(pos.self_elo), int(pos.opp_elo)
    return int(pos.opp_elo), int(pos.self_elo)


# model_key -> (module_path, class_name, default_kwargs)
ADAPTER_REGISTRY: dict[str, tuple[str, str, dict[str, Any]]] = {
    "allie_2_1": ("ponder.eval.adapters.allie", "AllieAdapter", {"mode": "raw"}),
    "allie_2_1_raw": ("ponder.eval.adapters.allie", "AllieAdapter", {"mode": "raw"}),
    "allie_2_1_calibrated": (
        "ponder.eval.adapters.allie",
        "AllieAdapter",
        {"mode": "calibrated"},
    ),
    "allie_2_1_calibrated_pikl": (
        "ponder.eval.adapters.allie",
        "AllieAdapter",
        {"mode": "calibrated"},
    ),
    "maia3_79m": (
        "ponder.eval.adapters.maia3",
        "Maia3Adapter",
        {"model_name": "maia3-79m", "mode": "raw"},
    ),
    "maia3_79m_raw": (
        "ponder.eval.adapters.maia3",
        "Maia3Adapter",
        {"model_name": "maia3-79m", "mode": "raw"},
    ),
    "maia3_79m_calibrated": (
        "ponder.eval.adapters.maia3",
        "Maia3Adapter",
        {"model_name": "maia3-79m", "mode": "calibrated"},
    ),
    "maia3_79m_calibrated_dial_temp": (
        "ponder.eval.adapters.maia3",
        "Maia3Adapter",
        {"model_name": "maia3-79m", "mode": "calibrated"},
    ),
    "maia3_23m": (
        "ponder.eval.adapters.maia3",
        "Maia3Adapter",
        {"model_name": "maia3-23m", "mode": "raw"},
    ),
    "temporal_79m": (
        "ponder.eval.adapters.temporal",
        "TemporalAdapter",
        {"checkpoint": "marvin_79m_cond_1650k"},
    ),
    "temporal_23m": (
        "ponder.eval.adapters.temporal",
        "TemporalAdapter",
        {"checkpoint": "marvin_23m_cond_1700k"},
    ),
    "temporal_23m_blind": (
        "ponder.eval.adapters.temporal",
        "TemporalAdapter",
        {"checkpoint": "marvin_23m_blind_1M"},
    ),
    "otter": ("ponder.eval.adapters.otter", "OtterAdapter", {}),
    "dsc_150m": ("ponder.eval.adapters.dsc", "DSCAdapter", {"model_id": "dsc-150m"}),
    "dsc_79m": ("ponder.eval.adapters.dsc", "DSCAdapter", {"model_id": "dsc-79m"}),
    "dsc_23m": ("ponder.eval.adapters.dsc", "DSCAdapter", {"model_id": "dsc-23m"}),
    "matilda": ("ponder.eval.adapters.matilda", "MatildaAdapter", {}),
    "ponder_sys1": ("ponder.eval.adapters.ponder_sys1", "PonderSys1Adapter", {}),
}


def available_adapters() -> tuple[str, ...]:
    return tuple(ADAPTER_REGISTRY.keys())


def _resolve_entry(model_key: str) -> tuple[str, str, dict[str, Any]]:
    key = model_key.strip().lower()
    if key not in ADAPTER_REGISTRY:
        valid = ", ".join(sorted(ADAPTER_REGISTRY))
        raise KeyError(f"unknown adapter key {model_key!r}; available: {valid}")
    return ADAPTER_REGISTRY[key]


def get_install_hint(model_key: str) -> str:
    """Return the upstream install command for a registered model without loading weights."""
    module_path, _, _ = _resolve_entry(model_key)
    mod = importlib.import_module(module_path)
    return str(getattr(mod, "INSTALL_HINT", ""))


def load_adapter(
    model_key: str,
    *,
    device: str = "cuda",
    **kwargs: Any,
) -> ModelAdapter:
    """Lazily import and instantiate a baseline adapter by registry key."""
    module_path, class_name, defaults = _resolve_entry(model_key)
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    merged = {**defaults, **kwargs}
    return cls(device=device, **merged)
