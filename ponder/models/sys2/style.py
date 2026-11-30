from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import chess
import numpy as np

from ponder.schema import EvalPosition

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

STYLE_DIM = 32
STYLE_RAW_DIM = 24

STYLE_RAW_NAMES: tuple[str, ...] = (
    "is_capture",
    "is_queen_trade",
    "is_check",
    "is_pawn_push",
    "is_center_move",
    "is_flank_move",
    "is_early_castle",
    "king_safety_exposure",
    "is_piece_development",
    "is_sacrifice_capture",
    "is_quiet_aggressive",
    "is_retreat_move",
    "is_promotion",
    "is_early_queen_move",
    "think_time_ratio",
    "is_rapid_move",
    "is_long_think",
    "clock_frac",
    "is_under_30s",
    "wp_drop",
    "is_blunder",
    "is_piece_drop",
    "is_endgame",
    "is_opening",
)

_CENTER_SQUARES = frozenset({chess.D4, chess.E4, chess.D5, chess.E5})
_FLANK_FILES = frozenset({0, 1, 6, 7})
_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
_BLUNDER_WP_CUTOFF = 0.20


def _king_ring_squares(king_sq: int) -> list[int]:
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    ring: list[int] = []
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            nf = kf + df
            nr = kr + dr
            if 0 <= nf <= 7 and 0 <= nr <= 7:
                ring.append(chess.square(nf, nr))
    return ring


def _king_safety_exposure(board_after: chess.Board, mover_color: bool, ply: int) -> float:
    king_sq = board_after.king(mover_color)
    if king_sq is None:
        return 0.0
    opp_color = not mover_color
    ring = _king_ring_squares(king_sq)
    attacked = sum(1 for sq in ring if board_after.is_attacked_by(opp_color, sq))
    ring_pressure = attacked / float(len(ring))

    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    shield_rank = kr + (1 if mover_color == chess.WHITE else -1)
    missing_shield = 0.0
    if 0 <= shield_rank <= 7:
        shield_files = [f for f in (kf - 1, kf, kf + 1) if 0 <= f <= 7]
        friendly_pawns = 0
        for f in shield_files:
            piece = board_after.piece_at(chess.square(f, shield_rank))
            if piece is not None and piece.color == mover_color and piece.piece_type == chess.PAWN:
                friendly_pawns += 1
        missing_shield = 1.0 - (friendly_pawns / float(len(shield_files)))

    # Weight direct enemy ring pressure higher than missing pawn shield; penalize uncastled center king.
    center_penalty = 0.15 if (ply >= 14 and kf in (3, 4) and kr in (0, 7)) else 0.0
    exposure = 0.65 * ring_pressure + 0.25 * missing_shield + center_penalty
    return float(max(0.0, min(1.0, exposure)))


def extract_move_style_stats(
    pos: EvalPosition,
    sf_wp_drop: float | None = None,
    is_piece_drop: bool = False,
) -> np.ndarray:
    stats = np.zeros(STYLE_RAW_DIM, dtype=np.float32)

    tc_base = max(float(pos.tc_base), 1.0)
    if pos.target_think_s is not None:
        think_s = max(0.0, float(pos.target_think_s))
        stats[14] = float(min(1.0, think_s / tc_base))
        stats[15] = 1.0 if think_s < 1.5 else 0.0
        stats[16] = 1.0 if think_s > 7.0 else 0.0

    if pos.self_clock_before is not None:
        clk = max(0.0, float(pos.self_clock_before))
        stats[17] = float(min(1.0, clk / tc_base))
        stats[18] = 1.0 if (pos.under_30s is True or clk < 30.0) else 0.0
    else:
        stats[17] = 0.5
        stats[18] = 1.0 if pos.under_30s is True else 0.0

    if sf_wp_drop is not None:
        drop = float(sf_wp_drop)
        if not math.isfinite(drop):
            raise ValueError(f"sf_wp_drop must be finite, got {sf_wp_drop!r}")
        clipped_drop = max(0.0, min(1.0, drop))
        stats[19] = clipped_drop
        stats[20] = 1.0 if drop > _BLUNDER_WP_CUTOFF else 0.0

    stats[21] = 1.0 if is_piece_drop else 0.0
    stats[22] = 1.0 if pos.phase == "endgame" else 0.0
    stats[23] = 1.0 if pos.phase == "opening" else 0.0

    if not pos.target_move:
        return stats

    board = chess.Board(pos.fen)
    move = chess.Move.from_uci(pos.target_move)
    if move not in board.legal_moves:
        raise ValueError(
            f"illegal target_move {pos.target_move!r} for position {pos.game_id}@{pos.ply}"
        )

    mover_color = board.turn
    opp_color = not mover_color
    mover_piece = board.piece_at(move.from_square)
    mover_type = mover_piece.piece_type if mover_piece is not None else chess.PAWN

    is_capture = board.is_capture(move)
    captured_type: int | None = None
    if is_capture:
        if board.is_en_passant(move):
            captured_type = chess.PAWN
        else:
            cap_piece = board.piece_at(move.to_square)
            captured_type = cap_piece.piece_type if cap_piece is not None else None

    is_queen_trade = (
        captured_type == chess.QUEEN
        and (mover_type == chess.QUEEN or bool(board.pieces(chess.QUEEN, mover_color)))
    )
    is_check = board.gives_check(move)
    is_pawn_push = mover_type == chess.PAWN and not is_capture
    is_center_move = move.to_square in _CENTER_SQUARES
    is_flank_move = chess.square_file(move.to_square) in _FLANK_FILES
    is_early_castle = board.is_castling(move) and pos.ply <= 20

    from_rank = chess.square_rank(move.from_square)
    to_rank = chess.square_rank(move.to_square)
    home_rank = 0 if mover_color == chess.WHITE else 7
    is_piece_development = (
        mover_type in (chess.KNIGHT, chess.BISHOP)
        and from_rank == home_rank
        and to_rank != home_rank
        and pos.ply < 24
    )
    is_retreat_move = (
        mover_type != chess.PAWN
        and (
            (mover_color == chess.WHITE and to_rank < from_rank)
            or (mover_color == chess.BLACK and to_rank > from_rank)
        )
    )
    is_promotion = move.promotion is not None
    is_early_queen_move = mover_type == chess.QUEEN and pos.ply < 16

    board_after = board.copy(stack=False)
    board_after.push(move)

    king_exposure = _king_safety_exposure(board_after, mover_color, pos.ply)

    is_sacrifice_capture = False
    if is_capture and captured_type is not None:
        mover_val = _PIECE_VALUES[mover_type]
        cap_val = _PIECE_VALUES[captured_type]
        if mover_val > cap_val and board_after.is_attacked_by(opp_color, move.to_square):
            is_sacrifice_capture = True

    in_opp_half = (to_rank >= 4) if mover_color == chess.WHITE else (to_rank <= 3)
    attacks_opp_piece = False
    if not is_capture and in_opp_half:
        for sq in board_after.attacks(move.to_square):
            target = board_after.piece_at(sq)
            if target is not None and target.color == opp_color:
                attacks_opp_piece = True
                break

    stats[0] = 1.0 if is_capture else 0.0
    stats[1] = 1.0 if is_queen_trade else 0.0
    stats[2] = 1.0 if is_check else 0.0
    stats[3] = 1.0 if is_pawn_push else 0.0
    stats[4] = 1.0 if is_center_move else 0.0
    stats[5] = 1.0 if is_flank_move else 0.0
    stats[6] = 1.0 if is_early_castle else 0.0
    stats[7] = king_exposure
    stats[8] = 1.0 if is_piece_development else 0.0
    stats[9] = 1.0 if is_sacrifice_capture else 0.0
    stats[10] = 1.0 if attacks_opp_piece else 0.0
    stats[11] = 1.0 if is_retreat_move else 0.0
    stats[12] = 1.0 if is_promotion else 0.0
    stats[13] = 1.0 if is_early_queen_move else 0.0
    return stats


def aggregate_player_style_stats(
    move_stats: Sequence[np.ndarray],
    *,
    prior_moves: float = 20.0,
) -> tuple[np.ndarray, float]:
    if prior_moves <= 0.0 or not math.isfinite(prior_moves):
        raise ValueError(f"prior_moves must be finite and > 0, got {prior_moves!r}")
    n = len(move_stats)
    if n == 0:
        return np.zeros(STYLE_RAW_DIM, dtype=np.float32), 0.0

    rows = []
    for idx, vec in enumerate(move_stats):
        arr = np.asarray(vec, dtype=np.float64)
        if arr.shape != (STYLE_RAW_DIM,):
            raise ValueError(
                f"move_stats[{idx}] expected shape ({STYLE_RAW_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"move_stats[{idx}] contains non-finite values")
        rows.append(arr)

    stacked = np.vstack(rows)
    summary = np.mean(stacked, axis=0).astype(np.float32)
    confidence = float(n / (n + prior_moves))
    return summary, confidence


def _deterministic_lift(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    if out_dim <= in_dim:
        return np.eye(in_dim, out_dim, dtype=np.float64)
    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((out_dim, in_dim))
    q, r = np.linalg.qr(gauss, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return q.T


def _elo_poly_basis(elos: np.ndarray, degree: int) -> np.ndarray:
    e = np.asarray(elos, dtype=np.float64).reshape(-1)
    elo_std = float(np.std(e))
    if elo_std <= 0.0 or not math.isfinite(elo_std):
        raise ValueError("elos must have finite non-zero variance")
    z = (e - float(np.mean(e))) / elo_std
    cols = [z ** p for p in range(1, degree + 1)]
    mat = np.column_stack(cols)
    mat -= np.mean(mat, axis=0, keepdims=True)
    return mat


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


class PlayerStyleEncoder:
    def __init__(
        self,
        *,
        dim: int = STYLE_DIM,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        projection: np.ndarray | None = None,
        mlp_weights: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.mean = (
            np.zeros(STYLE_RAW_DIM, dtype=np.float32)
            if mean is None
            else np.asarray(mean, dtype=np.float32).reshape(STYLE_RAW_DIM)
        )
        raw_std = (
            np.ones(STYLE_RAW_DIM, dtype=np.float32)
            if std is None
            else np.asarray(std, dtype=np.float32).reshape(STYLE_RAW_DIM)
        )
        self.std = np.where(raw_std < 1e-6, 1.0, raw_std).astype(np.float32)

        if mlp_weights is not None:
            self.mlp_weights: tuple[tuple[np.ndarray, np.ndarray], ...] | None = tuple(
                (np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32))
                for w, b in mlp_weights
            )
            self.projection = (
                None
                if projection is None
                else np.asarray(projection, dtype=np.float32).reshape(STYLE_RAW_DIM, self.dim)
            )
        else:
            self.mlp_weights = None
            if projection is None:
                proj = _deterministic_lift(STYLE_RAW_DIM, self.dim, seed=seed)
            else:
                proj = np.asarray(projection, dtype=np.float64)
                if proj.shape != (STYLE_RAW_DIM, self.dim):
                    raise ValueError(
                        f"projection shape {proj.shape} != ({STYLE_RAW_DIM}, {self.dim})"
                    )
            self.projection = proj.astype(np.float32)

    def _forward_raw(self, x_std: np.ndarray) -> np.ndarray:
        if self.mlp_weights is not None:
            h = x_std
            for idx, (w, b) in enumerate(self.mlp_weights):
                h = h @ w + b
                if idx < len(self.mlp_weights) - 1:
                    h = _gelu_np(h)
            return h
        assert self.projection is not None
        return x_std @ self.projection

    def encode(self, summary: np.ndarray, confidence: float = 1.0) -> np.ndarray:
        conf = float(confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError(f"confidence must lie in [0, 1], got {confidence!r}")
        arr = np.asarray(summary, dtype=np.float32)
        if arr.shape != (STYLE_RAW_DIM,):
            raise ValueError(f"summary shape {arr.shape} != ({STYLE_RAW_DIM},)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("summary contains non-finite values")
        if conf == 0.0:
            return np.zeros(self.dim, dtype=np.float32)

        x_std = (arr - self.mean) / self.std
        raw = self._forward_raw(x_std.reshape(1, -1)).reshape(-1)
        norm = float(np.linalg.norm(raw))
        if norm <= 1e-12 or not math.isfinite(norm):
            return np.zeros(self.dim, dtype=np.float32)
        return ((raw / norm) * conf).astype(np.float32)

    def encode_batch(
        self,
        summaries: np.ndarray,
        confidences: np.ndarray | float = 1.0,
    ) -> np.ndarray:
        arr = np.asarray(summaries, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != STYLE_RAW_DIM:
            raise ValueError(f"summaries shape {arr.shape} != (N, {STYLE_RAW_DIM})")
        if not np.all(np.isfinite(arr)):
            raise ValueError("summaries contain non-finite values")
        n = arr.shape[0]
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        if isinstance(confidences, (int, float)):
            conf_arr = np.full(n, float(confidences), dtype=np.float32)
        else:
            conf_arr = np.asarray(confidences, dtype=np.float32).reshape(-1)
            if conf_arr.shape[0] != n:
                raise ValueError(f"confidences length {conf_arr.shape[0]} != batch size {n}")
        if np.any(~np.isfinite(conf_arr)) or np.any(conf_arr < 0.0) or np.any(conf_arr > 1.0):
            raise ValueError("all confidences must lie in [0, 1]")

        x_std = (arr - self.mean[None, :]) / self.std[None, :]
        raw = self._forward_raw(x_std)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        unit = np.where(norms > 1e-12, raw / safe_norms, 0.0)
        return (unit * conf_arr[:, None]).astype(np.float32)

    def encode_moves(
        self,
        move_stats: Sequence[np.ndarray],
        *,
        prior_moves: float = 20.0,
    ) -> np.ndarray:
        summary, conf = aggregate_player_style_stats(move_stats, prior_moves=prior_moves)
        return self.encode(summary, confidence=conf)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dim": self.dim,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "projection": None if self.projection is None else self.projection.tolist(),
            "mlp_weights": (
                None
                if self.mlp_weights is None
                else [[w.tolist(), b.tolist()] for w, b in self.mlp_weights]
            ),
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlayerStyleEncoder:
        raw_mlp = data.get("mlp_weights")
        mlp_weights = (
            None
            if raw_mlp is None
            else tuple((np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in raw_mlp)
        )
        proj = data.get("projection")
        return cls(
            dim=int(data["dim"]),
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            projection=None if proj is None else np.asarray(proj, dtype=np.float32),
            mlp_weights=mlp_weights,
        )

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PlayerStyleEncoder:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def fit_elo_disentangled_projection(
    X: np.ndarray,
    elos: np.ndarray,
    dim: int = STYLE_DIM,
    *,
    poly_degree: int = 3,
    whiten_reg: float = 1e-2,
    seed: int = 0,
) -> PlayerStyleEncoder:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != STYLE_RAW_DIM:
        raise ValueError(f"X shape {arr.shape} != (N, {STYLE_RAW_DIM})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X contains non-finite values")
    n = arr.shape[0]
    elo_arr = np.asarray(elos, dtype=np.float64).reshape(-1)
    if elo_arr.shape[0] != n:
        raise ValueError(f"elos length {elo_arr.shape[0]} != X rows {n}")
    if not np.all(np.isfinite(elo_arr)):
        raise ValueError("elos contains non-finite values")
    if poly_degree < 1:
        raise ValueError(f"poly_degree must be >= 1, got {poly_degree}")
    if n < poly_degree + 2:
        raise ValueError(f"need at least {poly_degree + 2} samples, got {n}")
    if whiten_reg < 0.0 or not math.isfinite(whiten_reg):
        raise ValueError(f"whiten_reg must be finite and >= 0, got {whiten_reg!r}")

    mean = np.mean(arr, axis=0)
    raw_std = np.std(arr, axis=0)
    std = np.where(raw_std < 1e-6, 1.0, raw_std)
    x_std = (arr - mean[None, :]) / std[None, :]

    # Project onto the orthogonal complement of Cov(x_std, [e, e^2, ..., e^d]) so every
    # projected coordinate has zero linear covariance with the Elo polynomial basis.
    basis = _elo_poly_basis(elo_arr, poly_degree)
    cross_cov = (x_std.T @ basis) / float(n)
    u_m, s_m, _ = np.linalg.svd(cross_cov, full_matrices=True)
    if s_m.size > 0 and s_m[0] > 0.0:
        rank = int(np.sum(s_m > 1e-8 * s_m[0]))
    else:
        rank = 0
    rank = min(rank, STYLE_RAW_DIM - 1)
    q_null = u_m[:, rank:]

    y_null = x_std @ q_null
    _, s_y, vt_y = np.linalg.svd(y_null / math.sqrt(float(n)), full_matrices=False)
    active = s_y > 1e-6
    if np.any(active):
        v_keep = vt_y[active].T
        inv_scale = 1.0 / np.sqrt(s_y[active] ** 2 + whiten_reg)
        w_whiten = q_null @ (v_keep * inv_scale[None, :])
    else:
        w_whiten = q_null

    lift = _deterministic_lift(w_whiten.shape[1], dim, seed=seed)
    projection = w_whiten @ lift
    return PlayerStyleEncoder(
        dim=dim,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        projection=projection.astype(np.float32),
        seed=seed,
    )


def _fit_ridge(x_train: np.ndarray, y_train: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    x_mean = np.mean(x_train, axis=0)
    y_mean = float(np.mean(y_train))
    xc = x_train - x_mean[None, :]
    yc = y_train - y_mean
    d = xc.shape[1]
    gram = xc.T @ xc + alpha * np.eye(d, dtype=np.float64)
    rhs = xc.T @ yc
    weights = np.linalg.solve(gram, rhs)
    intercept = y_mean - float(x_mean @ weights)
    return weights, intercept


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot <= 0.0:
        raise ValueError("y_true must have non-zero variance for R^2")
    return 1.0 - (ss_res / ss_tot)


def evaluate_elo_leakage_r2(
    style_vectors: np.ndarray,
    elos: np.ndarray,
    *,
    train_frac: float = 0.7,
    seed: int = 0,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> float:
    x = np.asarray(style_vectors, dtype=np.float64)
    y = np.asarray(elos, dtype=np.float64).reshape(-1)
    if x.ndim != 2:
        raise ValueError(f"style_vectors must be 2D, got shape {x.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"style_vectors rows {x.shape[0]} != elos length {y.shape[0]}")
    if x.shape[0] < 4:
        raise ValueError(f"need at least 4 samples for held-out probe, got {x.shape[0]}")
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must lie in (0, 1), got {train_frac!r}")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("style_vectors and elos must be finite")
    if not alphas or any(a <= 0.0 or not math.isfinite(a) for a in alphas):
        raise ValueError("alphas must be positive finite values")

    n = x.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = max(2, min(n - 2, int(round(n * train_frac))))
    tr_idx = perm[:n_train]
    te_idx = perm[n_train:]

    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_te, y_te = x[te_idx], y[te_idx]

    if float(np.var(y_te)) <= 0.0:
        raise ValueError("held-out elos must have non-zero variance")

    # Select strongest ridge regularization via 5-fold CV inside the training split.
    n_folds = min(5, n_train)
    best_alpha = float(alphas[0])
    if n_folds >= 2 and len(alphas) > 1:
        fold_ids = np.arange(n_train) % n_folds
        best_mse = float("inf")
        for alpha in alphas:
            mse_sum = 0.0
            for fold in range(n_folds):
                val_mask = fold_ids == fold
                fit_mask = ~val_mask
                w, b = _fit_ridge(x_tr[fit_mask], y_tr[fit_mask], float(alpha))
                pred_val = x_tr[val_mask] @ w + b
                mse_sum += float(np.sum((y_tr[val_mask] - pred_val) ** 2))
            if mse_sum < best_mse:
                best_mse = mse_sum
                best_alpha = float(alpha)

    w_final, b_final = _fit_ridge(x_tr, y_tr, best_alpha)
    y_pred = x_te @ w_final + b_final
    return float(_r2_score(y_te, y_pred))


if HAS_TORCH:

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
            ctx.lambd = float(lambd)
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            return -ctx.lambd * grad_output, None

    def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return GradReverse.apply(x, lambd)

    class TorchPlayerStyleEncoder(nn.Module):
        def __init__(
            self,
            *,
            raw_dim: int = STYLE_RAW_DIM,
            dim: int = STYLE_DIM,
            hidden_dim: int = 64,
            input_proj: np.ndarray | None = None,
        ) -> None:
            super().__init__()
            self.raw_dim = raw_dim
            self.dim = dim
            if input_proj is None:
                proj_t = torch.eye(raw_dim, dtype=torch.float32)
            else:
                proj_t = torch.tensor(input_proj, dtype=torch.float32)
                if tuple(proj_t.shape) != (raw_dim, raw_dim):
                    raise ValueError(
                        f"input_proj shape {tuple(proj_t.shape)} != ({raw_dim}, {raw_dim})"
                    )
            self.register_buffer("input_proj", proj_t)
            self.fc1 = nn.Linear(raw_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, dim)
            self.recon_head = nn.Linear(dim, raw_dim)
            self.elo_head = nn.Sequential(
                nn.Linear(dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def encode_tensor(
            self,
            x_std: torch.Tensor,
            confidence: torch.Tensor | float = 1.0,
        ) -> torch.Tensor:
            x_proj = x_std @ self.input_proj
            h = F.gelu(self.fc1(x_proj))
            z = self.fc2(h)
            z = F.normalize(z, p=2, dim=-1, eps=1e-12)
            if isinstance(confidence, (int, float)):
                return z * float(confidence)
            return z * confidence.unsqueeze(-1)

        def forward(
            self,
            x_std: torch.Tensor,
            *,
            grl_lambda: float = 1.0,
            confidence: torch.Tensor | float = 1.0,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z = self.encode_tensor(x_std, confidence=confidence)
            recon = self.recon_head(z)
            elo_pred = self.elo_head(grad_reverse(z, grl_lambda)).squeeze(-1)
            return z, recon, elo_pred

        def to_numpy_encoder(
            self,
            mean: np.ndarray,
            std: np.ndarray,
        ) -> PlayerStyleEncoder:
            proj_np = self.input_proj.detach().cpu().numpy()
            w1 = proj_np @ self.fc1.weight.detach().cpu().numpy().T
            b1 = self.fc1.bias.detach().cpu().numpy()
            w2 = self.fc2.weight.detach().cpu().numpy().T
            b2 = self.fc2.bias.detach().cpu().numpy()
            return PlayerStyleEncoder(
                dim=self.dim,
                mean=mean,
                std=std,
                mlp_weights=((w1, b1), (w2, b2)),
            )

    def train_style_encoder(
        X: np.ndarray,
        elos: np.ndarray,
        *,
        dim: int = STYLE_DIM,
        hidden_dim: int = 64,
        epochs: int = 200,
        lr: float = 3e-3,
        adv_weight: float = 2.0,
        cov_weight: float = 10.0,
        grl_lambda: float = 1.0,
        poly_degree: int = 3,
        seed: int = 0,
    ) -> PlayerStyleEncoder:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != STYLE_RAW_DIM:
            raise ValueError(f"X shape {arr.shape} != (N, {STYLE_RAW_DIM})")
        elo_arr = np.asarray(elos, dtype=np.float64).reshape(-1)
        if elo_arr.shape[0] != arr.shape[0]:
            raise ValueError(f"elos length {elo_arr.shape[0]} != X rows {arr.shape[0]}")

        torch.manual_seed(seed)
        n = arr.shape[0]
        mean = np.mean(arr, axis=0)
        raw_std = np.std(arr, axis=0)
        std = np.where(raw_std < 1e-6, 1.0, raw_std)
        x_std = (arr - mean[None, :]) / std[None, :]

        # Combine Elo-polynomial nullspace projection with GRL adversarial training
        # and explicit cross-covariance penalty on the L2-normalized latent vector.
        basis = _elo_poly_basis(elo_arr, poly_degree)
        basis_std = np.std(basis, axis=0)
        basis_norm = basis / np.where(basis_std < 1e-6, 1.0, basis_std)[None, :]

        cross_cov = (x_std.T @ basis) / float(n)
        u_m, s_m, _ = np.linalg.svd(cross_cov, full_matrices=True)
        rank = int(np.sum(s_m > 1e-8 * s_m[0])) if (s_m.size > 0 and s_m[0] > 0.0) else 0
        rank = min(rank, STYLE_RAW_DIM - 1)
        q_null = u_m[:, rank:]
        p_null = (q_null @ q_null.T).astype(np.float32)

        x_target = x_std @ p_null
        elo_z = (elo_arr - float(np.mean(elo_arr))) / max(float(np.std(elo_arr)), 1e-6)

        x_t = torch.tensor(x_std, dtype=torch.float32)
        target_t = torch.tensor(x_target, dtype=torch.float32)
        elo_t = torch.tensor(elo_z, dtype=torch.float32)
        basis_t = torch.tensor(basis_norm, dtype=torch.float32)

        model = TorchPlayerStyleEncoder(
            raw_dim=STYLE_RAW_DIM,
            dim=dim,
            hidden_dim=hidden_dim,
            input_proj=p_null,
        )
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            z, recon, elo_pred = model(x_t, grl_lambda=grl_lambda)
            recon_loss = F.mse_loss(recon, target_t)
            adv_loss = F.mse_loss(elo_pred, elo_t)
            z_centered = z - z.mean(dim=0, keepdim=True)
            z_std = torch.sqrt((z_centered ** 2).mean(dim=0, keepdim=True) + 1e-6)
            z_norm = z_centered / z_std
            corr_zb = (z_norm.T @ basis_t) / float(n)
            cov_loss = (corr_zb ** 2).sum()
            loss = recon_loss + adv_weight * adv_loss + cov_weight * cov_loss
            loss.backward()
            opt.step()

        model.eval()
        return model.to_numpy_encoder(mean=mean.astype(np.float32), std=std.astype(np.float32))

else:

    class GradReverse:  # type: ignore[no-redef]
        @staticmethod
        def apply(*args: Any, **kwargs: Any) -> Any:
            raise ImportError("PyTorch is required for GradReverse")

    def grad_reverse(*args: Any, **kwargs: Any) -> Any:
        raise ImportError("PyTorch is required for grad_reverse")

    class TorchPlayerStyleEncoder:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required for TorchPlayerStyleEncoder")

    def train_style_encoder(*args: Any, **kwargs: Any) -> PlayerStyleEncoder:
        raise ImportError(
            "PyTorch is required for train_style_encoder; use fit_elo_disentangled_projection"
        )
