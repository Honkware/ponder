from __future__ import annotations

from typing import Any

_ARCH_EXPORTS = {
    "ArmName",
    "BoardSelfAttention",
    "BoardStem",
    "FactorizedPolicyHead",
    "GABBlock",
    "HistoryCrossAttention",
    "HistoryEncoder",
    "PonderSys1Model",
    "RMSNorm",
    "SwiGLUFFN",
    "Sys1Config",
    "Sys1Output",
    "TemporalStem",
}


def __getattr__(name: str) -> Any:
    if name in _ARCH_EXPORTS:
        from ponder.models.sys1 import arch

        return getattr(arch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
from ponder.models.sys1.encoding import (
    CANONICAL_MOVES,
    HISTORY_FEAT_DIM,
    HISTORY_LEN,
    MOVE_FROM_SQUARES,
    MOVE_PROMO_TYPES,
    MOVE_TO_IDX,
    MOVE_TO_SQUARES,
    PHASE_BUCKETS,
    SPEED_BUCKETS,
    SQUARE_FEAT_DIM,
    TEMPORAL_FEAT_DIM,
    THINK_BINS,
    THINK_BIN_CENTERS,
    THINK_MAX_S,
    VOCAB_SIZE,
    canonicalize_board,
    canonicalize_move,
    encode_board,
    encode_position,
    move_to_vocab_idx,
    think_probs_to_seconds,
    think_s_to_bin,
    uncanonicalize_move,
)

__all__ = [
    "ArmName",
    "BoardSelfAttention",
    "BoardStem",
    "CANONICAL_MOVES",
    "FactorizedPolicyHead",
    "GABBlock",
    "HISTORY_FEAT_DIM",
    "HISTORY_LEN",
    "HistoryCrossAttention",
    "HistoryEncoder",
    "MOVE_FROM_SQUARES",
    "MOVE_PROMO_TYPES",
    "MOVE_TO_IDX",
    "MOVE_TO_SQUARES",
    "PHASE_BUCKETS",
    "PonderSys1Model",
    "RMSNorm",
    "SPEED_BUCKETS",
    "SQUARE_FEAT_DIM",
    "SwiGLUFFN",
    "Sys1Config",
    "Sys1Output",
    "TEMPORAL_FEAT_DIM",
    "THINK_BINS",
    "THINK_BIN_CENTERS",
    "THINK_MAX_S",
    "TemporalStem",
    "VOCAB_SIZE",
    "canonicalize_board",
    "canonicalize_move",
    "encode_board",
    "encode_position",
    "move_to_vocab_idx",
    "think_probs_to_seconds",
    "think_s_to_bin",
    "uncanonicalize_move",
]
