from __future__ import annotations

import math
from typing import Any

import chess
import numpy as np

from ponder.schema import EvalPosition

SQUARE_FEAT_DIM = 18
TEMPORAL_FEAT_DIM = 24
HISTORY_LEN = 20
HISTORY_FEAT_DIM = 12
THINK_BINS = 64
THINK_MAX_S = 300.0

SPEED_BUCKETS: tuple[str, ...] = (
    "bullet",
    "blitz",
    "rapid_10_0",
    "rapid_15_10",
    "rapid_other",
    "classical",
)
_SPEED_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(SPEED_BUCKETS)}

PHASE_BUCKETS: tuple[str, ...] = (
    "opening",
    "middlegame",
    "endgame",
)
_PHASE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(PHASE_BUCKETS)}

# White pieces (mover in canonical POV) occupy channels 0..5, opponent 6..11.
_PIECE_TYPE_TO_CHANNEL: dict[int, int] = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

# Material value divided by 9.0 for moved-piece history feature.
_PIECE_VALUE: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

_UNDERPROMO_CHARS: tuple[str, ...] = ("n", "b", "r")
_PROMO_CHAR_TO_TYPE: dict[str, int] = {"n": 1, "b": 2, "r": 3}

_QUEEN_DIRS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
_KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
)

_RANK_FLIP = str.maketrans("12345678", "87654321")


def _build_canonical_vocab() -> tuple[
    tuple[str, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Deterministically build the 1858-move white-POV canonical UCI vocabulary.

    Covers all 1456 queen-like ray moves, 336 knight hops, and 66 white pawn
    underpromotions (n, b, r) from rank 7 to rank 8. Queen promotions share
    indices with their 4-character base move (e.g. e7e8q -> e7e8).
    """
    moves: list[str] = []
    from_sqs: list[int] = []
    to_sqs: list[int] = []
    promo_types: list[int] = []

    for from_sq in range(64):
        r0, f0 = divmod(from_sq, 8)
        from_name = chess.square_name(from_sq)

        for dr, df in _QUEEN_DIRS:
            r, f = r0 + dr, f0 + df
            while 0 <= r < 8 and 0 <= f < 8:
                to_sq = r * 8 + f
                moves.append(from_name + chess.square_name(to_sq))
                from_sqs.append(from_sq)
                to_sqs.append(to_sq)
                promo_types.append(0)
                r += dr
                f += df

        for dr, df in _KNIGHT_DELTAS:
            r, f = r0 + dr, f0 + df
            if 0 <= r < 8 and 0 <= f < 8:
                to_sq = r * 8 + f
                moves.append(from_name + chess.square_name(to_sq))
                from_sqs.append(from_sq)
                to_sqs.append(to_sq)
                promo_types.append(0)

    # White pawn underpromotions from rank 7 (index 6) to rank 8 (index 7).
    for f0 in range(8):
        from_sq = 6 * 8 + f0
        from_name = chess.square_name(from_sq)
        for df in (-1, 0, 1):
            f1 = f0 + df
            if 0 <= f1 < 8:
                to_sq = 7 * 8 + f1
                base = from_name + chess.square_name(to_sq)
                for promo_ch in _UNDERPROMO_CHARS:
                    moves.append(base + promo_ch)
                    from_sqs.append(from_sq)
                    to_sqs.append(to_sq)
                    promo_types.append(_PROMO_CHAR_TO_TYPE[promo_ch])

    return (
        tuple(moves),
        np.asarray(from_sqs, dtype=np.int64),
        np.asarray(to_sqs, dtype=np.int64),
        np.asarray(promo_types, dtype=np.int64),
    )


def _normalize_queen_promo(uci: str) -> str:
    """Map valid white-POV queen promotions (e.g. e7e8q) to their base 4-char key."""
    if (
        len(uci) == 5
        and uci[4] == "q"
        and uci[1] == "7"
        and uci[3] == "8"
        and abs(ord(uci[0]) - ord(uci[2])) <= 1
    ):
        return uci[:4]
    return uci


class _CanonicalMoveDict(dict[str, int]):
    """Exact 1858-entry move-to-index map that also resolves rank-8 queen promos."""

    def __getitem__(self, key: str) -> int:
        return super().__getitem__(_normalize_queen_promo(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(_normalize_queen_promo(key))
        return False

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(_normalize_queen_promo(key), default)


CANONICAL_MOVES, MOVE_FROM_SQUARES, MOVE_TO_SQUARES, MOVE_PROMO_TYPES = _build_canonical_vocab()
VOCAB_SIZE: int = len(CANONICAL_MOVES)
MOVE_TO_IDX: dict[str, int] = _CanonicalMoveDict((mv, i) for i, mv in enumerate(CANONICAL_MOVES))

assert VOCAB_SIZE == 1858, f"expected 1858 canonical moves, got {VOCAB_SIZE}"

# Log-spaced think time bin centers in [0.0, 300.0] seconds.
_LOG1P_THINK_MAX = math.log1p(THINK_MAX_S)
THINK_BIN_CENTERS: np.ndarray = np.expm1(
    np.linspace(0.0, _LOG1P_THINK_MAX, THINK_BINS, dtype=np.float64)
).astype(np.float32)
THINK_BIN_CENTERS[0] = 0.0
THINK_BIN_CENTERS[-1] = THINK_MAX_S


def _flip_uci_ranks(uci: str) -> str:
    if len(uci) not in (4, 5):
        raise ValueError(f"invalid UCI move string: {uci!r}")
    return uci[0] + uci[1].translate(_RANK_FLIP) + uci[2] + uci[3].translate(_RANK_FLIP) + uci[4:]


def canonicalize_move(uci: str, flip: bool) -> str:
    """Convert a real-board UCI move into white-POV canonical orientation."""
    uci_clean = uci.strip().lower()
    if len(uci_clean) not in (4, 5):
        raise ValueError(f"invalid UCI move string: {uci!r}")
    return _flip_uci_ranks(uci_clean) if flip else uci_clean


def uncanonicalize_move(uci: str, flip: bool) -> str:
    """Convert a white-POV canonical UCI move back into real-board orientation."""
    uci_clean = uci.strip().lower()
    if len(uci_clean) not in (4, 5):
        raise ValueError(f"invalid UCI move string: {uci!r}")
    return _flip_uci_ranks(uci_clean) if flip else uci_clean


def move_to_vocab_idx(uci: str) -> int:
    """Look up a canonical white-POV UCI move in the 1858-move vocabulary."""
    return MOVE_TO_IDX[uci]


def canonicalize_board(board: chess.Board) -> tuple[chess.Board, bool]:
    """Return (white-POV board, flip) where flip=True iff Black was to move."""
    if board.turn == chess.WHITE:
        return board.copy(stack=False), False
    return board.mirror(), True


def think_s_to_bin(t: float) -> int:
    """Map think duration in seconds to nearest log-spaced bin index in [0, THINK_BINS - 1]."""
    clamped = min(max(float(t), 0.0), THINK_MAX_S)
    pos = math.log1p(clamped) / _LOG1P_THINK_MAX * (THINK_BINS - 1)
    idx = int(round(pos))
    return min(max(idx, 0), THINK_BINS - 1)


def think_probs_to_seconds(probs: np.ndarray) -> float | np.ndarray:
    """Compute expected think time in seconds from bin probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape[-1] != THINK_BINS:
        raise ValueError(f"expected last dim {THINK_BINS}, got shape {arr.shape}")
    expected = arr @ THINK_BIN_CENTERS.astype(np.float64)
    if arr.ndim == 1:
        return float(expected)
    return expected.astype(np.float32)


def encode_board(
    board: chess.Board,
    *,
    repetition_count: int = 1,
) -> tuple[np.ndarray, chess.Board, bool]:
    """Encode a chess.Board into canonical (64, 18) float32 square features."""
    canon, flip = canonicalize_board(board)
    feats = np.zeros((64, SQUARE_FEAT_DIM), dtype=np.float32)

    for sq, piece in canon.piece_map().items():
        ch = _PIECE_TYPE_TO_CHANNEL[piece.piece_type]
        if piece.color == chess.BLACK:
            ch += 6
        feats[sq, ch] = 1.0

    if canon.has_kingside_castling_rights(chess.WHITE):
        feats[:, 12] = 1.0
    if canon.has_queenside_castling_rights(chess.WHITE):
        feats[:, 13] = 1.0
    if canon.has_kingside_castling_rights(chess.BLACK):
        feats[:, 14] = 1.0
    if canon.has_queenside_castling_rights(chess.BLACK):
        feats[:, 15] = 1.0

    if canon.ep_square is not None:
        feats[int(canon.ep_square), 16] = 1.0

    halfmove = min(max(float(canon.halfmove_clock), 0.0), 100.0) / 100.0
    if repetition_count >= 3:
        rep_fifty = 1.0
    elif repetition_count == 2:
        rep_fifty = max(halfmove, 0.5)
    else:
        rep_fifty = halfmove
    feats[:, 17] = rep_fifty

    return feats, canon, flip


def _encode_temporal(pos: EvalPosition) -> np.ndarray:
    vec = np.zeros((TEMPORAL_FEAT_DIM,), dtype=np.float32)

    self_elo = float(pos.self_elo)
    opp_elo = float(pos.opp_elo)
    tc_base = max(0.0, float(pos.tc_base))
    tc_inc = max(0.0, float(pos.tc_inc))

    vec[0] = (self_elo - 1600.0) / 600.0
    vec[1] = (opp_elo - 1600.0) / 600.0
    vec[2] = (self_elo - opp_elo) / 400.0
    vec[3] = math.log1p(tc_base) / 8.0
    vec[4] = math.log1p(tc_inc) / 4.0
    vec[5] = 1.0 if tc_inc > 0.0 else 0.0

    speed_key = "rapid_other" if pos.speed == "rapid" else pos.speed
    speed_idx = _SPEED_TO_IDX.get(speed_key)
    if speed_idx is not None:
        vec[6 + speed_idx] = 1.0

    if pos.self_clock_before is not None and tc_base > 0.0:
        self_frac = min(max(float(pos.self_clock_before) / tc_base, 0.0), 2.0)
    else:
        self_frac = 0.5

    if pos.opp_clock_before is not None and tc_base > 0.0:
        opp_frac = min(max(float(pos.opp_clock_before) / tc_base, 0.0), 2.0)
    else:
        opp_frac = 0.5

    self_clk_s = (
        max(0.0, float(pos.self_clock_before))
        if pos.self_clock_before is not None
        else 0.5 * tc_base
    )
    opp_clk_s = (
        max(0.0, float(pos.opp_clock_before))
        if pos.opp_clock_before is not None
        else 0.5 * tc_base
    )

    if pos.under_30s is not None:
        under_30 = float(pos.under_30s)
    elif pos.self_clock_before is not None:
        under_30 = 1.0 if float(pos.self_clock_before) < 30.0 else 0.0
    else:
        under_30 = 0.0

    vec[12] = self_frac
    vec[13] = opp_frac
    vec[14] = math.log1p(self_clk_s) / 8.0
    vec[15] = math.log1p(opp_clk_s) / 8.0
    vec[16] = under_30
    vec[17] = min(max(float(pos.ply), 0.0), 120.0) / 120.0

    phase_idx = _PHASE_TO_IDX.get(pos.phase)
    if phase_idx is not None:
        vec[18 + phase_idx] = 1.0

    # Last-3 think times (most recent first in slots 21, 22, 23; right-padded with 0.0).
    if pos.think_prefix:
        recent = pos.think_prefix[-3:]
        for offset, think_s in enumerate(reversed(recent)):
            vec[21 + offset] = math.log1p(max(0.0, float(think_s))) / 4.0

    return vec


def _replay_and_encode_history(
    pos: EvalPosition,
) -> tuple[chess.Board, np.ndarray, np.ndarray, int]:
    """Replay moves_prefix to build the final board, canonical history, and repetition count."""
    history_feats = np.zeros((HISTORY_LEN, HISTORY_FEAT_DIM), dtype=np.float32)
    history_mask = np.zeros((HISTORY_LEN,), dtype=np.bool_)

    if not pos.moves_prefix:
        board = chess.Board(pos.fen)
        return board, history_feats, history_mask, 1

    board = chess.Board()
    n_moves = len(pos.moves_prefix)
    start_idx = max(0, n_moves - HISTORY_LEN)
    # Parity of moves_prefix from standard startpos determines the final side to move.
    final_flip = (n_moves % 2) == 1

    has_thinks = len(pos.think_prefix) == n_moves
    has_clocks = len(pos.clocks_prefix) == n_moves
    tc_base = max(0.0, float(pos.tc_base))

    def _placement_key(b: chess.Board) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            b.pawns,
            b.knights,
            b.bishops,
            b.rooks,
            b.queens,
            b.kings,
            b.occupied_co[chess.WHITE],
            b.occupied_co[chess.BLACK],
        )

    seen: dict[tuple[int, int, int, int, int, int, int, int], int] = {_placement_key(board): 1}

    for idx, uci in enumerate(pos.moves_prefix):
        mv = chess.Move.from_uci(uci)
        if idx >= start_idx:
            piece = board.piece_at(mv.from_square)
            piece_val = _PIECE_VALUE.get(piece.piece_type, 0.0) if piece is not None else 0.0
            is_capture = 1.0 if board.is_capture(mv) else 0.0
            is_promo = mv.promotion is not None
            board.push(mv)
            is_check_or_promo = 1.0 if (is_promo or board.is_check()) else 0.0

            c_from = mv.from_square ^ 56 if final_flip else mv.from_square
            c_to = mv.to_square ^ 56 if final_flip else mv.to_square
            from_rank, from_file = divmod(c_from, 8)
            to_rank, to_file = divmod(c_to, 8)

            think_val = (
                math.log1p(max(0.0, float(pos.think_prefix[idx]))) / 4.0
                if has_thinks
                else 0.0
            )
            if has_clocks and tc_base > 0.0:
                clk_frac = min(max(float(pos.clocks_prefix[idx]) / tc_base, 0.0), 2.0)
            else:
                clk_frac = 0.5
            is_self = 1.0 if ((idx % 2 == 0) == (not final_flip)) else 0.0

            slot = idx - start_idx
            history_feats[slot, 0] = c_from / 63.0
            history_feats[slot, 1] = c_to / 63.0
            history_feats[slot, 2] = from_rank / 7.0
            history_feats[slot, 3] = from_file / 7.0
            history_feats[slot, 4] = to_rank / 7.0
            history_feats[slot, 5] = to_file / 7.0
            history_feats[slot, 6] = piece_val / 9.0
            history_feats[slot, 7] = is_capture
            history_feats[slot, 8] = is_check_or_promo
            history_feats[slot, 9] = think_val
            history_feats[slot, 10] = clk_frac
            history_feats[slot, 11] = is_self
            history_mask[slot] = True
        else:
            board.push(mv)

        key = _placement_key(board)
        seen[key] = seen.get(key, 0) + 1

    rep_count = seen.get(_placement_key(board), 1)
    return board, history_feats, history_mask, rep_count


def encode_position(pos: EvalPosition) -> dict[str, Any]:
    """Encode an EvalPosition into canonical model inputs for Ponder Sys1."""
    board, history_feats, history_mask, rep_count = _replay_and_encode_history(pos)
    board_feats, canon_board, flip = encode_board(board, repetition_count=rep_count)
    temporal_feats = _encode_temporal(pos)

    legal_mask = np.zeros((VOCAB_SIZE,), dtype=np.bool_)
    for mv in canon_board.legal_moves:
        legal_mask[MOVE_TO_IDX[mv.uci()]] = True

    return {
        "board_feats": board_feats,
        "temporal_feats": temporal_feats,
        "history_feats": history_feats,
        "history_mask": history_mask,
        "legal_mask": legal_mask,
        "flip": flip,
    }
