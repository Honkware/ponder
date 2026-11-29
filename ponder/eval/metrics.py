from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import chess
import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

from ponder.schema import EvalPosition, Prediction, coarse_speed

DEFAULT_ELO_EDGES: tuple[int, ...] = (
    600,
    1000,
    1200,
    1400,
    1600,
    1800,
    2000,
    2200,
    2400,
    2600,
    3200,
)

_METRIC_FIELDS = frozenset(
    {
        "top1",
        "top3",
        "top5",
        "nll",
        "wdl_brier",
        "wdl_logloss",
        "wdl_acc",
        "think_ae",
    }
)


@dataclass(slots=True, frozen=True)
class PositionScore:
    game_id: str
    ply: int
    top1: float | None
    top3: float | None
    top5: float | None
    nll: float | None
    wdl_brier: float | None
    wdl_logloss: float | None
    wdl_acc: float | None
    wdl_expected: float | None
    mover_outcome: int
    think_ae: float | None
    think_pred: float | None
    think_target: float | None
    resign_pred: float | None
    resign_target: bool


@dataclass(slots=True, frozen=True)
class EvalSummary:
    n_positions: int
    n_games: int
    n_move_positions: int
    top1: float | None
    top3: float | None
    top5: float | None
    nll: float | None
    wdl_brier: float | None
    wdl_logloss: float | None
    wdl_acc: float | None
    wdl_auc: float | None
    think_mae: float | None
    think_median_ae: float | None
    think_pearson_r: float | None
    think_spearman_rho: float | None
    resign_precision: float | None
    resign_recall: float | None
    resign_f1: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "n_positions": self.n_positions,
            "n_games": self.n_games,
            "n_move_positions": self.n_move_positions,
            "top1": self.top1,
            "top3": self.top3,
            "top5": self.top5,
            "nll": self.nll,
            "wdl_brier": self.wdl_brier,
            "wdl_logloss": self.wdl_logloss,
            "wdl_acc": self.wdl_acc,
            "wdl_auc": self.wdl_auc,
            "think_mae": self.think_mae,
            "think_median_ae": self.think_median_ae,
            "think_pearson_r": self.think_pearson_r,
            "think_spearman_rho": self.think_spearman_rho,
            "resign_precision": self.resign_precision,
            "resign_recall": self.resign_recall,
            "resign_f1": self.resign_f1,
        }


@dataclass(slots=True, frozen=True)
class BootstrapCI:
    mean: float
    lo: float
    hi: float
    n_clusters: int
    n_boot: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "mean": self.mean,
            "lo": self.lo,
            "hi": self.hi,
            "n_clusters": self.n_clusters,
            "n_boot": self.n_boot,
        }


def validate_move_probs(
    fen: str,
    move_probs: Mapping[str, float],
    *,
    tol: float = 1e-3,
) -> dict[str, float]:
    board = chess.Board(fen)
    legal = {mv.uci() for mv in board.legal_moves}
    return _validate_probs_against_legal(legal, move_probs, tol=tol)


def _validate_probs_against_legal(
    legal: set[str],
    move_probs: Mapping[str, float],
    *,
    tol: float = 1e-3,
) -> dict[str, float]:
    if not move_probs:
        raise ValueError("move_probs must not be empty")
    cleaned: dict[str, float] = {}
    total = 0.0
    for uci, raw_p in move_probs.items():
        if uci not in legal:
            raise ValueError(f"illegal move {uci!r} in move_probs")
        p = float(raw_p)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"move probability for {uci!r} out of [0, 1]: {raw_p!r}")
        cleaned[uci] = p
        total += p
    if total <= 0.0 or abs(total - 1.0) > tol:
        raise ValueError(f"move_probs sum {total:.6f} deviates from 1.0 by more than {tol}")
    return {uci: p / total for uci, p in cleaned.items()}


def validate_wdl(
    wdl: tuple[float, float, float],
    *,
    tol: float = 1e-3,
) -> tuple[float, float, float]:
    if len(wdl) != 3:
        raise ValueError(f"wdl must have length 3, got {len(wdl)}")
    vals = [float(x) for x in wdl]
    for v in vals:
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"wdl probability out of [0, 1]: {v!r}")
    total = vals[0] + vals[1] + vals[2]
    if total <= 0.0 or abs(total - 1.0) > tol:
        raise ValueError(f"wdl sum {total:.6f} deviates from 1.0 by more than {tol}")
    return (vals[0] / total, vals[1] / total, vals[2] / total)


def score_position(
    pos: EvalPosition,
    pred: Prediction,
    *,
    eps: float = 1e-12,
    tol: float = 1e-3,
) -> PositionScore:
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0, 1), got {eps}")

    top1: float | None = None
    top3: float | None = None
    top5: float | None = None
    nll: float | None = None

    if pos.target_move:
        board = chess.Board(pos.fen)
        legal = {mv.uci() for mv in board.legal_moves}
        if pos.target_move not in legal:
            raise ValueError(f"target_move {pos.target_move!r} is illegal for position {pos.game_id}@{pos.ply}")
        probs = _validate_probs_against_legal(legal, pred.move_probs, tol=tol)
        ranked = [
            uci for uci, p in sorted(probs.items(), key=lambda kv: (-kv[1], kv[0])) if p > 0.0
        ]
        target_p = probs.get(pos.target_move, 0.0)
        top1 = 1.0 if pos.target_move in ranked[:1] else 0.0
        top3 = 1.0 if pos.target_move in ranked[:3] else 0.0
        top5 = 1.0 if pos.target_move in ranked[:5] else 0.0
        nll = -math.log(max(target_p, eps))
    elif pred.move_probs:
        validate_move_probs(pos.fen, pred.move_probs, tol=tol)

    wdl_brier: float | None = None
    wdl_logloss: float | None = None
    wdl_acc: float | None = None
    wdl_expected: float | None = None
    if pred.wdl is not None:
        w, d, l = validate_wdl(pred.wdl, tol=tol)
        wdl_expected = w + 0.5 * d
        if pos.mover_outcome == 1:
            target_expected = 1.0
            true_idx = 0
        elif pos.mover_outcome == 0:
            target_expected = 0.5
            true_idx = 1
        elif pos.mover_outcome == -1:
            target_expected = 0.0
            true_idx = 2
        else:
            raise ValueError(f"invalid mover_outcome: {pos.mover_outcome!r}")
        wdl_brier = (wdl_expected - target_expected) ** 2
        wdl_logloss = -math.log(max((w, d, l)[true_idx], eps))
        pred_idx = 0 if (w >= d and w >= l) else (1 if d >= l else 2)
        wdl_acc = 1.0 if pred_idx == true_idx else 0.0

    think_pred: float | None = None
    think_target: float | None = pos.target_think_s
    think_ae: float | None = None
    if pred.think_s is not None:
        tp = float(pred.think_s)
        if not math.isfinite(tp) or tp < 0.0:
            raise ValueError(f"think_s must be finite and >= 0, got {pred.think_s!r}")
        think_pred = tp
        if think_target is not None:
            think_ae = abs(tp - float(think_target))

    resign_pred: float | None = None
    if pred.resign_prob is not None:
        rp = float(pred.resign_prob)
        if not math.isfinite(rp) or rp < 0.0 or rp > 1.0:
            raise ValueError(f"resign_prob must be in [0, 1], got {pred.resign_prob!r}")
        resign_pred = rp

    return PositionScore(
        game_id=pos.game_id,
        ply=pos.ply,
        top1=top1,
        top3=top3,
        top5=top5,
        nll=nll,
        wdl_brier=wdl_brier,
        wdl_logloss=wdl_logloss,
        wdl_acc=wdl_acc,
        wdl_expected=wdl_expected,
        mover_outcome=pos.mover_outcome,
        think_ae=think_ae,
        think_pred=think_pred,
        think_target=think_target,
        resign_pred=resign_pred,
        resign_target=pos.target_resign,
    )


def score_positions(
    positions: Sequence[EvalPosition],
    predictions: Sequence[Prediction],
    *,
    eps: float = 1e-12,
    tol: float = 1e-3,
) -> list[PositionScore]:
    if len(positions) != len(predictions):
        raise ValueError(
            f"positions length {len(positions)} != predictions length {len(predictions)}"
        )
    return [
        score_position(pos, pred, eps=eps, tol=tol)
        for pos, pred in zip(positions, predictions, strict=True)
    ]


def roc_auc_exact(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float | None:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"y_true shape {y.shape} != y_score shape {s.shape}")
    if y.size == 0:
        return None
    pos_mask = y == 1
    neg_mask = y == 0
    if int(pos_mask.sum() + neg_mask.sum()) != y.size:
        raise ValueError("y_true must contain only binary labels 0 and 1")
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(s, method="average")
    pos_rank_sum = float(ranks[pos_mask].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _mean_or_none(vals: list[float]) -> float | None:
    return None if not vals else float(np.mean(vals))


def _safe_corr(x: list[float], y: list[float], *, spearman: bool) -> float | None:
    if len(x) < 2:
        return None
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if np.ptp(ax) == 0.0 or np.ptp(ay) == 0.0:
        return None
    stat = spearmanr(ax, ay).statistic if spearman else pearsonr(ax, ay).statistic
    val = float(stat)
    return val if math.isfinite(val) else None


def summarize_scores(
    scores: Sequence[PositionScore],
    *,
    resign_threshold: float = 0.5,
) -> EvalSummary:
    n_positions = len(scores)
    n_games = len({s.game_id for s in scores})

    top1_vals = [s.top1 for s in scores if s.top1 is not None]
    top3_vals = [s.top3 for s in scores if s.top3 is not None]
    top5_vals = [s.top5 for s in scores if s.top5 is not None]
    nll_vals = [s.nll for s in scores if s.nll is not None]

    wdl_brier_vals = [s.wdl_brier for s in scores if s.wdl_brier is not None]
    wdl_ll_vals = [s.wdl_logloss for s in scores if s.wdl_logloss is not None]
    wdl_acc_vals = [s.wdl_acc for s in scores if s.wdl_acc is not None]

    auc_labels: list[int] = []
    auc_scores: list[float] = []
    for s in scores:
        if s.wdl_expected is not None and s.mover_outcome != 0:
            auc_labels.append(1 if s.mover_outcome == 1 else 0)
            auc_scores.append(s.wdl_expected)
    wdl_auc = roc_auc_exact(auc_labels, auc_scores)

    think_aes: list[float] = []
    think_preds: list[float] = []
    think_targets: list[float] = []
    for s in scores:
        if s.think_ae is not None and s.think_pred is not None and s.think_target is not None:
            think_aes.append(s.think_ae)
            think_preds.append(s.think_pred)
            think_targets.append(s.think_target)

    think_mae = _mean_or_none(think_aes)
    think_median_ae = None if not think_aes else float(np.median(think_aes))
    think_pearson = _safe_corr(think_preds, think_targets, spearman=False)
    think_spearman = _safe_corr(think_preds, think_targets, spearman=True)

    resign_pairs = [(s.resign_pred, s.resign_target) for s in scores if s.resign_pred is not None]
    if resign_pairs:
        tp = sum(1 for p, t in resign_pairs if p >= resign_threshold and t)
        fp = sum(1 for p, t in resign_pairs if p >= resign_threshold and not t)
        fn = sum(1 for p, t in resign_pairs if p < resign_threshold and t)
        resign_precision: float | None = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        resign_recall: float | None = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = resign_precision + resign_recall
        resign_f1: float | None = (2.0 * resign_precision * resign_recall / denom) if denom > 0.0 else 0.0
    else:
        resign_precision = None
        resign_recall = None
        resign_f1 = None

    return EvalSummary(
        n_positions=n_positions,
        n_games=n_games,
        n_move_positions=len(top1_vals),
        top1=_mean_or_none(top1_vals),
        top3=_mean_or_none(top3_vals),
        top5=_mean_or_none(top5_vals),
        nll=_mean_or_none(nll_vals),
        wdl_brier=_mean_or_none(wdl_brier_vals),
        wdl_logloss=_mean_or_none(wdl_ll_vals),
        wdl_acc=_mean_or_none(wdl_acc_vals),
        wdl_auc=wdl_auc,
        think_mae=think_mae,
        think_median_ae=think_median_ae,
        think_pearson_r=think_pearson,
        think_spearman_rho=think_spearman,
        resign_precision=resign_precision,
        resign_recall=resign_recall,
        resign_f1=resign_f1,
    )


def elo_bin(elo: int, edges: Sequence[int] = DEFAULT_ELO_EDGES) -> str:
    if len(edges) < 2:
        raise ValueError("elo edges must contain at least 2 boundaries")
    if elo < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= elo < hi:
            return f"{lo}_{hi}"
    return f">={edges[-1]}"


def stratified_summary(
    positions: Sequence[EvalPosition],
    predictions: Sequence[Prediction],
    *,
    elo_edges: Sequence[int] = DEFAULT_ELO_EDGES,
    eps: float = 1e-12,
    tol: float = 1e-3,
    resign_threshold: float = 0.5,
) -> dict[str, dict[str, EvalSummary]]:
    scores = score_positions(positions, predictions, eps=eps, tol=tol)
    return stratify_scores(
        positions,
        scores,
        elo_edges=elo_edges,
        resign_threshold=resign_threshold,
    )


def stratify_scores(
    positions: Sequence[EvalPosition],
    scores: Sequence[PositionScore],
    *,
    elo_edges: Sequence[int] = DEFAULT_ELO_EDGES,
    resign_threshold: float = 0.5,
) -> dict[str, dict[str, EvalSummary]]:
    if len(positions) != len(scores):
        raise ValueError(f"positions length {len(positions)} != scores length {len(scores)}")

    axes: dict[str, dict[str, list[PositionScore]]] = {
        "speed": defaultdict(list),
        "coarse_speed": defaultdict(list),
        "clock_band": defaultdict(list),
        "think_band": defaultdict(list),
        "under_30s": defaultdict(list),
        "phase": defaultdict(list),
        "elo_bin": defaultdict(list),
    }

    for pos, sc in zip(positions, scores, strict=True):
        axes["speed"][pos.speed].append(sc)
        axes["coarse_speed"][coarse_speed(pos.speed)].append(sc)
        if pos.clock_band is not None:
            axes["clock_band"][pos.clock_band].append(sc)
        if pos.think_band is not None:
            axes["think_band"][pos.think_band].append(sc)
        if pos.under_30s is not None:
            axes["under_30s"]["true" if pos.under_30s else "false"].append(sc)
        axes["phase"][pos.phase].append(sc)
        axes["elo_bin"][elo_bin(pos.self_elo, elo_edges)].append(sc)

    return {
        axis: {
            bucket: summarize_scores(bucket_scores, resign_threshold=resign_threshold)
            for bucket, bucket_scores in sorted(buckets.items())
        }
        for axis, buckets in axes.items()
    }


def paired_cluster_ci_values(
    game_ids: Sequence[str],
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    if not (len(game_ids) == len(values_a) == len(values_b)):
        raise ValueError("game_ids, values_a, and values_b must have identical length")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    sums_by_game: dict[str, float] = defaultdict(float)
    counts_by_game: dict[str, int] = defaultdict(int)
    for gid, va, vb in zip(game_ids, values_a, values_b, strict=True):
        sums_by_game[gid] += float(va) - float(vb)
        counts_by_game[gid] += 1

    if not sums_by_game:
        raise ValueError("no paired observations available for bootstrap CI")

    keys = sorted(sums_by_game.keys())
    cluster_sums = np.array([sums_by_game[k] for k in keys], dtype=np.float64)
    cluster_counts = np.array([counts_by_game[k] for k in keys], dtype=np.float64)
    n_clusters = len(keys)
    point_mean = float(cluster_sums.sum() / cluster_counts.sum())

    if n_clusters == 1:
        return BootstrapCI(
            mean=point_mean,
            lo=point_mean,
            hi=point_mean,
            n_clusters=1,
            n_boot=n_boot,
        )

    rng = np.random.default_rng(seed)
    # Chunk bootstrap index generation so large (n_boot, n_clusters) grids stay bounded in RAM.
    chunk_size = max(1, min(n_boot, 4_000_000 // n_clusters))
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    offset = 0
    while offset < n_boot:
        step = min(chunk_size, n_boot - offset)
        idx = rng.integers(0, n_clusters, size=(step, n_clusters))
        boot_deltas[offset : offset + step] = (
            cluster_sums[idx].sum(axis=1) / cluster_counts[idx].sum(axis=1)
        )
        offset += step

    lo, hi = np.quantile(boot_deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        mean=point_mean,
        lo=float(lo),
        hi=float(hi),
        n_clusters=n_clusters,
        n_boot=n_boot,
    )


def paired_cluster_ci(
    scores_a: Sequence[PositionScore],
    scores_b: Sequence[PositionScore],
    *,
    metric: str = "top1",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    if metric not in _METRIC_FIELDS:
        raise ValueError(f"unsupported metric {metric!r}; expected one of {sorted(_METRIC_FIELDS)}")
    if len(scores_a) != len(scores_b):
        raise ValueError(f"scores_a length {len(scores_a)} != scores_b length {len(scores_b)}")

    gids: list[str] = []
    vals_a: list[float] = []
    vals_b: list[float] = []
    for sa, sb in zip(scores_a, scores_b, strict=True):
        if sa.game_id != sb.game_id or sa.ply != sb.ply:
            raise ValueError(
                f"misaligned paired scores: ({sa.game_id}, {sa.ply}) != ({sb.game_id}, {sb.ply})"
            )
        va = getattr(sa, metric)
        vb = getattr(sb, metric)
        if va is None or vb is None:
            continue
        gids.append(sa.game_id)
        vals_a.append(float(va))
        vals_b.append(float(vb))

    return paired_cluster_ci_values(
        gids,
        vals_a,
        vals_b,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
