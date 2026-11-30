from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Mapping, Protocol, Sequence

import chess

from ponder.eval.forensics import (
    CandidateEval,
    UciEvaluator,
    classify_blunder,
    classify_candidates,
    inject_clock,
)
from ponder.eval.metrics import validate_move_probs, validate_wdl
from ponder.models.sys2.style import (
    STYLE_DIM,
    PlayerStyleEncoder,
    aggregate_player_style_stats,
    extract_move_style_stats,
)
from ponder.schema import EvalPosition, Prediction, clock_bucket, game_phase

BELLMAN_TAGS: frozenset[str] = frozenset(
    {"practical_best", "engine_only_fragile", "human_blunder", "solid"}
)
HORIZON_CATEGORIES: frozenset[str] = frozenset(
    {
        "1_ply_blunder",
        "short_tactic_2_3ply",
        "deep_calculation_4plus",
        "practical_trap",
        "sound",
    }
)
FRAGILITY_LEVELS: frozenset[str] = frozenset({"low", "moderate", "high"})


class PolicyFn(Protocol):
    def __call__(self, pos: EvalPosition) -> Prediction: ...


class ValueFn(Protocol):
    def __call__(self, pos: EvalPosition) -> float: ...


class EvalFn(Protocol):
    def __call__(
        self,
        board: chess.Board,
        *,
        depth: int | None = None,
        multipv: int = 1,
    ) -> list[CandidateEval]: ...


def eval_fn_from_uci(evaluator: UciEvaluator, *, base_nodes: int = 1000) -> EvalFn:
    if base_nodes < 1:
        raise ValueError(f"base_nodes must be >= 1, got {base_nodes}")

    def _eval(
        board: chess.Board,
        *,
        depth: int | None = None,
        multipv: int = 1,
    ) -> list[CandidateEval]:
        # Scale node budget exponentially with requested ply depth for UciEvaluator backends.
        d = 4 if depth is None else max(1, int(depth))
        nodes = int(base_nodes * (2 ** (d - 1)))
        return evaluator.evaluate(board, nodes=nodes, multipv=multipv)

    return _eval


@dataclass(slots=True, frozen=True)
class BellmanIntervention:
    move_uci: str
    q_human: float
    q_engine: float
    practical_edge: float
    human_prior_prob: float
    recommended_tag: str

    def __post_init__(self) -> None:
        if self.recommended_tag not in BELLMAN_TAGS:
            raise ValueError(
                f"invalid recommended_tag {self.recommended_tag!r}; expected one of {sorted(BELLMAN_TAGS)}"
            )

    def to_dict(self) -> dict[str, str | float]:
        return {
            "move_uci": self.move_uci,
            "q_human": float(self.q_human),
            "q_engine": float(self.q_engine),
            "practical_edge": float(self.practical_edge),
            "human_prior_prob": float(self.human_prior_prob),
            "recommended_tag": self.recommended_tag,
        }


@dataclass(slots=True, frozen=True)
class HorizonTrapBreakdown:
    move_uci: str
    category: str
    wp_by_horizon: dict[int, float]
    max_drop_horizon: int | None
    trap_score: float
    summary: str

    def __post_init__(self) -> None:
        if self.category not in HORIZON_CATEGORIES:
            raise ValueError(
                f"invalid category {self.category!r}; expected one of {sorted(HORIZON_CATEGORIES)}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "move_uci": self.move_uci,
            "category": self.category,
            "wp_by_horizon": {int(k): float(v) for k, v in self.wp_by_horizon.items()},
            "max_drop_horizon": self.max_drop_horizon,
            "trap_score": float(self.trap_score),
            "summary": self.summary,
        }


@dataclass(slots=True, frozen=True)
class ClockFragilityReport:
    js_divergence_90_to_5: float
    top1_move_comfortable: str
    top1_move_critical: str
    top1_flipped: bool
    expected_blunder_rate_comfortable: float
    expected_blunder_rate_critical: float
    blunder_rate_delta: float
    fragility_level: str

    def __post_init__(self) -> None:
        if self.fragility_level not in FRAGILITY_LEVELS:
            raise ValueError(
                f"invalid fragility_level {self.fragility_level!r}; expected one of {sorted(FRAGILITY_LEVELS)}"
            )

    def to_dict(self) -> dict[str, str | float | bool]:
        return {
            "js_divergence_90_to_5": float(self.js_divergence_90_to_5),
            "top1_move_comfortable": self.top1_move_comfortable,
            "top1_move_critical": self.top1_move_critical,
            "top1_flipped": bool(self.top1_flipped),
            "expected_blunder_rate_comfortable": float(self.expected_blunder_rate_comfortable),
            "expected_blunder_rate_critical": float(self.expected_blunder_rate_critical),
            "blunder_rate_delta": float(self.blunder_rate_delta),
            "fragility_level": self.fragility_level,
        }


@dataclass(slots=True, frozen=True)
class PlayerCoachingProfile:
    player_id: str
    n_moves: int
    style_vector: list[float]
    blunder_rate: float
    piece_drop_share: float
    tactical_oversight_share: float
    critical_clock_blunder_rate: float
    phase_accuracy: dict[str, float]
    top_weaknesses: list[str]

    def __post_init__(self) -> None:
        if len(self.style_vector) != STYLE_DIM:
            raise ValueError(
                f"style_vector length {len(self.style_vector)} != {STYLE_DIM}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "player_id": self.player_id,
            "n_moves": int(self.n_moves),
            "style_vector": [float(v) for v in self.style_vector],
            "blunder_rate": float(self.blunder_rate),
            "piece_drop_share": float(self.piece_drop_share),
            "tactical_oversight_share": float(self.tactical_oversight_share),
            "critical_clock_blunder_rate": float(self.critical_clock_blunder_rate),
            "phase_accuracy": {str(k): float(v) for k, v in self.phase_accuracy.items()},
            "top_weaknesses": list(self.top_weaknesses),
        }


def advance_position(pos: EvalPosition, move_uci: str) -> EvalPosition:
    board = chess.Board(pos.fen)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"illegal move {move_uci!r} for FEN {pos.fen!r}")
    board.push(move)

    next_ply = pos.ply + 1
    if len(pos.moves_prefix) == pos.ply:
        next_prefix = pos.moves_prefix + (move_uci,)
    else:
        next_prefix = ()

    if pos.clocks_prefix and len(pos.clocks_prefix) == pos.ply and pos.self_clock_before is not None:
        next_clocks = pos.clocks_prefix + (float(pos.self_clock_before),)
    else:
        next_clocks = ()

    if pos.think_prefix and len(pos.think_prefix) == pos.ply:
        next_thinks = pos.think_prefix + (0.0,)
    else:
        next_thinks = ()

    next_self_clk = pos.opp_clock_before
    next_opp_clk = pos.self_clock_before
    next_band = None if next_self_clk is None else clock_bucket(next_self_clk, pos.tc_base)
    next_under_30 = None if next_self_clk is None else (next_self_clk < 30.0)

    return replace(
        pos,
        ply=next_ply,
        fen=board.fen(),
        moves_prefix=next_prefix,
        clocks_prefix=next_clocks,
        think_prefix=next_thinks,
        target_move="",
        target_think_s=None,
        target_resign=False,
        mover_outcome=-pos.mover_outcome,
        self_elo=pos.opp_elo,
        opp_elo=pos.self_elo,
        self_clock_before=next_self_clk,
        opp_clock_before=next_opp_clk,
        clock_band=next_band,
        think_band=None,
        under_30s=next_under_30,
        phase=game_phase(board, next_ply),
    )


def jensen_shannon_divergence(
    probs_p: Mapping[str, float],
    probs_q: Mapping[str, float],
) -> float:
    keys = set(probs_p.keys()) | set(probs_q.keys())
    if not keys:
        raise ValueError("distributions must not be empty")
    jsd = 0.0
    for k in keys:
        p = float(probs_p.get(k, 0.0))
        q = float(probs_q.get(k, 0.0))
        if p < 0.0 or q < 0.0 or not (math.isfinite(p) and math.isfinite(q)):
            raise ValueError(f"invalid probability for key {k!r}: p={p!r}, q={q!r}")
        m = 0.5 * (p + q)
        if p > 0.0 and m > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0 and m > 0.0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(max(0.0, min(1.0, jsd)))


def _human_value_at(
    pos: EvalPosition,
    policy_fn: PolicyFn,
    value_fn: ValueFn | None,
) -> float:
    if value_fn is not None:
        val = float(value_fn(pos))
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"value_fn returned out-of-range value {val!r}")
        return val
    pred = policy_fn(pos)
    if pred.wdl is None:
        raise ValueError("policy_fn prediction must include wdl when value_fn is not provided")
    w, d, _ = validate_wdl(pred.wdl)
    return float(w + 0.5 * d)


def _eval_move_wp(
    board: chess.Board,
    move_uci: str,
    eval_fn: EvalFn,
    *,
    depth: int | None,
) -> tuple[float, CandidateEval | None]:
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"illegal move {move_uci!r} for FEN {board.fen()!r}")
    board_after = board.copy(stack=False)
    board_after.push(move)
    if board_after.is_checkmate():
        return 1.0, None
    if board_after.is_game_over():
        return 0.5, None
    replies = eval_fn(board_after, depth=depth, multipv=1)
    if not replies:
        raise ValueError(f"eval_fn returned no candidates for position after {move_uci!r}")
    top_reply = replies[0]
    return float(max(0.0, min(1.0, 1.0 - float(top_reply.wdl_expected)))), top_reply


def _top_move(probs: Mapping[str, float]) -> str:
    return min(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))[0]


def compute_bellman_interventions(
    pos: EvalPosition,
    policy_fn: PolicyFn,
    eval_fn: EvalFn,
    *,
    value_fn: ValueFn | None = None,
    candidate_moves: Sequence[str] | None = None,
    top_k_candidates: int = 5,
    reply_top_k: int = 5,
    eval_depth: int | None = 6,
    blunder_threshold: float = 0.15,
    fragile_edge_threshold: float = 0.08,
    engine_best_tol: float = 0.05,
) -> list[BellmanIntervention]:
    if top_k_candidates < 1:
        raise ValueError(f"top_k_candidates must be >= 1, got {top_k_candidates}")
    if reply_top_k < 1:
        raise ValueError(f"reply_top_k must be >= 1, got {reply_top_k}")

    board = chess.Board(pos.fen)
    legal_set = {mv.uci() for mv in board.legal_moves}
    if not legal_set:
        return []

    root_pred = policy_fn(pos)
    human_probs = validate_move_probs(pos.fen, root_pred.move_probs)

    engine_cands = eval_fn(
        board,
        depth=eval_depth,
        multipv=min(max(top_k_candidates, 1), len(legal_set)),
    )
    engine_wp_map: dict[str, float] = {
        c.move_uci: float(max(0.0, min(1.0, c.wdl_expected))) for c in engine_cands
    }

    if candidate_moves is not None:
        ordered_cands: list[str] = []
        seen: set[str] = set()
        for mv in candidate_moves:
            if mv not in legal_set:
                raise ValueError(f"illegal candidate move {mv!r}")
            if mv not in seen:
                seen.add(mv)
                ordered_cands.append(mv)
    else:
        ordered_cands = []
        seen = set()
        for c in engine_cands[:top_k_candidates]:
            if c.move_uci in legal_set and c.move_uci not in seen:
                seen.add(c.move_uci)
                ordered_cands.append(c.move_uci)
        human_ranked = sorted(human_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        for mv, _ in human_ranked[:top_k_candidates]:
            if mv not in seen:
                seen.add(mv)
                ordered_cands.append(mv)

    if not ordered_cands:
        return []

    raw_rows: list[tuple[str, float, float, float, float]] = []
    for mv in ordered_cands:
        if mv in engine_wp_map:
            q_engine = engine_wp_map[mv]
        else:
            q_engine, _ = _eval_move_wp(board, mv, eval_fn, depth=eval_depth)

        pos_after = advance_position(pos, mv)
        board_after = chess.Board(pos_after.fen)
        if board_after.is_checkmate():
            q_human = 1.0
        elif board_after.is_game_over():
            q_human = 0.5
        else:
            opp_pred = policy_fn(pos_after)
            opp_probs = validate_move_probs(pos_after.fen, opp_pred.move_probs)
            top_replies = sorted(opp_probs.items(), key=lambda kv: (-kv[1], kv[0]))[:reply_top_k]
            reply_mass = sum(p for _, p in top_replies)
            q_acc = 0.0
            for reply_uci, raw_p in top_replies:
                weight = raw_p / reply_mass if reply_mass > 0.0 else (1.0 / len(top_replies))
                pos_s2 = advance_position(pos_after, reply_uci)
                board_s2 = chess.Board(pos_s2.fen)
                if board_s2.is_checkmate():
                    v_s2 = 0.0
                elif board_s2.is_game_over():
                    v_s2 = 0.5
                else:
                    v_s2 = _human_value_at(pos_s2, policy_fn, value_fn)
                q_acc += weight * v_s2
            q_human = float(max(0.0, min(1.0, q_acc)))

        practical_edge = float(q_human - q_engine)
        prior_prob = float(human_probs.get(mv, 0.0))
        raw_rows.append((mv, q_human, q_engine, practical_edge, prior_prob))

    best_q_human = max(row[1] for row in raw_rows)
    best_q_engine = max(row[2] for row in raw_rows)
    best_human_move = min(raw_rows, key=lambda r: (-r[1], -r[3], -r[2], r[0]))[0]

    interventions: list[BellmanIntervention] = []
    for mv, q_human, q_engine, practical_edge, prior_prob in raw_rows:
        if mv == best_human_move:
            tag = "practical_best"
        elif (
            (best_q_engine - q_engine) <= engine_best_tol
            and practical_edge <= -fragile_edge_threshold
            and (best_q_human - q_human) >= 0.05
        ):
            tag = "engine_only_fragile"
        elif (best_q_human - q_human) >= blunder_threshold:
            tag = "human_blunder"
        else:
            tag = "solid"

        interventions.append(
            BellmanIntervention(
                move_uci=mv,
                q_human=q_human,
                q_engine=q_engine,
                practical_edge=practical_edge,
                human_prior_prob=prior_prob,
                recommended_tag=tag,
            )
        )

    interventions.sort(key=lambda x: (-x.q_human, -x.practical_edge, -x.q_engine, x.move_uci))
    return interventions


def analyze_horizon_trap(
    pos: EvalPosition,
    move_uci: str,
    eval_fn: EvalFn,
    *,
    policy_fn: PolicyFn | None = None,
    horizons: Sequence[int] = (1, 2, 3, 4, 6),
    drop_threshold: float = 0.10,
    blunder_wp_cutoff: float = 0.15,
    practical_trap_threshold: float = 0.08,
    reply_top_k: int = 5,
) -> HorizonTrapBreakdown:
    sorted_horizons = sorted({int(h) for h in horizons})
    if not sorted_horizons or sorted_horizons[0] < 1:
        raise ValueError(f"horizons must contain positive integers, got {horizons!r}")

    board = chess.Board(pos.fen)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"illegal move {move_uci!r} for FEN {pos.fen!r}")

    wp_by_horizon: dict[int, float] = {}
    drops_by_horizon: dict[int, float] = {}
    for h in sorted_horizons:
        base_cands = eval_fn(board, depth=h, multipv=1)
        if not base_cands:
            raise ValueError(f"eval_fn returned no candidates at depth {h}")
        best_wp = float(max(0.0, min(1.0, base_cands[0].wdl_expected)))
        move_wp, _ = _eval_move_wp(board, move_uci, eval_fn, depth=h)
        wp_by_horizon[h] = move_wp
        drops_by_horizon[h] = max(0.0, best_wp - move_wp)

    peak_drop = max(drops_by_horizon.values())
    max_drop_horizon: int | None = None
    if peak_drop >= drop_threshold:
        prev_drop = 0.0
        best_inc = -1.0
        for h in sorted_horizons:
            inc = drops_by_horizon[h] - prev_drop
            if inc > best_inc:
                best_inc = inc
                max_drop_horizon = h
            prev_drop = drops_by_horizon[h]

    shallow_h = sorted_horizons[0]
    deep_h = sorted_horizons[-1]
    shallow_advantage = max(0.0, wp_by_horizon[shallow_h] - wp_by_horizon[deep_h])

    opp_blunder_prob = 0.0
    board_after = board.copy(stack=False)
    board_after.push(move)
    if policy_fn is not None and not board_after.is_game_over():
        pos_after = advance_position(pos, move_uci)
        opp_pred = policy_fn(pos_after)
        opp_probs = validate_move_probs(pos_after.fen, opp_pred.move_probs)
        legal_after = board_after.legal_moves.count()
        opp_cands = eval_fn(
            board_after,
            depth=deep_h,
            multipv=min(max(reply_top_k, 1), legal_after),
        )
        if opp_cands:
            opp_best_wp = max(float(c.wdl_expected) for c in opp_cands)
            opp_wp_map = {c.move_uci: float(c.wdl_expected) for c in opp_cands}
            for reply_uci, p in opp_probs.items():
                if p <= 0.0:
                    continue
                if reply_uci in opp_wp_map:
                    reply_wp = opp_wp_map[reply_uci]
                else:
                    reply_wp, _ = _eval_move_wp(board_after, reply_uci, eval_fn, depth=deep_h)
                if (opp_best_wp - reply_wp) >= blunder_wp_cutoff:
                    opp_blunder_prob += p

    trap_score = float(max(0.0, min(1.0, shallow_advantage * opp_blunder_prob)))

    if max_drop_horizon is None:
        category = "sound"
        summary = (
            f"Move {move_uci} holds up across depths {shallow_h}-{deep_h} "
            f"(max drop {peak_drop:.2f})."
        )
    elif max_drop_horizon == 1:
        category = "1_ply_blunder"
        summary = (
            f"Move {move_uci} drops {drops_by_horizon[1]:.2f} WP immediately at 1-ply "
            f"(direct refutation)."
        )
    elif trap_score >= practical_trap_threshold:
        category = "practical_trap"
        summary = (
            f"Move {move_uci} is refuted at depth {max_drop_horizon} "
            f"(drop {drops_by_horizon[max_drop_horizon]:.2f}), but sets a practical trap "
            f"(trap score {trap_score:.2f}, opp blunder prob {opp_blunder_prob:.2f})."
        )
    elif max_drop_horizon <= 3:
        category = "short_tactic_2_3ply"
        summary = (
            f"Move {move_uci} misses a {max_drop_horizon}-ply tactic "
            f"(drop {drops_by_horizon[max_drop_horizon]:.2f} WP)."
        )
    else:
        category = "deep_calculation_4plus"
        summary = (
            f"Move {move_uci} fails only under deep calculation at depth {max_drop_horizon} "
            f"(drop {drops_by_horizon[max_drop_horizon]:.2f} WP)."
        )

    return HorizonTrapBreakdown(
        move_uci=move_uci,
        category=category,
        wp_by_horizon=wp_by_horizon,
        max_drop_horizon=max_drop_horizon,
        trap_score=trap_score,
        summary=summary,
    )


def assess_clock_fragility(
    pos: EvalPosition,
    policy_fn: PolicyFn,
    eval_fn: EvalFn | None = None,
    *,
    move_classes: Mapping[str, str] | None = None,
    comfortable_frac: float = 0.90,
    critical_frac: float = 0.05,
    eval_depth: int | None = 4,
) -> ClockFragilityReport:
    if move_classes is None and eval_fn is None:
        raise ValueError("either eval_fn or move_classes must be provided")

    pos_comf = inject_clock([pos], comfortable_frac)[0]
    pos_crit = inject_clock([pos], critical_frac)[0]

    p_comf = validate_move_probs(pos.fen, policy_fn(pos_comf).move_probs)
    p_crit = validate_move_probs(pos.fen, policy_fn(pos_crit).move_probs)

    jsd = jensen_shannon_divergence(p_comf, p_crit)
    top1_comf = _top_move(p_comf)
    top1_crit = _top_move(p_crit)
    top1_flipped = top1_comf != top1_crit

    if move_classes is not None:
        classes_map = dict(move_classes)
        for mv in set(p_comf.keys()) | set(p_crit.keys()):
            if mv not in classes_map:
                raise ValueError(f"missing move class for legal move {mv!r}")
    else:
        assert eval_fn is not None
        board = chess.Board(pos.fen)
        legal_count = board.legal_moves.count()
        cands = eval_fn(board, depth=eval_depth, multipv=max(1, legal_count))
        by_uci = {c.move_uci: c for c in cands}
        needed_moves = {mv for mv, p in p_comf.items() if p > 0.0} | {
            mv for mv, p in p_crit.items() if p > 0.0
        }
        for mv in sorted(needed_moves):
            if mv not in by_uci:
                wp, _ = _eval_move_wp(board, mv, eval_fn, depth=eval_depth)
                by_uci[mv] = CandidateEval(
                    move_uci=mv,
                    cp=int(round((wp - 0.5) * 1000.0)),
                    mate=None,
                    wdl_expected=wp,
                )
        annotations = classify_candidates(list(by_uci.values()))
        classes_map = {uci: ann.move_class for uci, ann in annotations.items()}

    blunder_comf = float(sum(p for mv, p in p_comf.items() if classes_map[mv] == "blunder"))
    blunder_crit = float(sum(p for mv, p in p_crit.items() if classes_map[mv] == "blunder"))
    delta = float(blunder_crit - blunder_comf)

    if delta >= 0.10 or jsd >= 0.20 or (top1_flipped and delta >= 0.05):
        level = "high"
    elif delta >= 0.03 or jsd >= 0.05 or top1_flipped:
        level = "moderate"
    else:
        level = "low"

    return ClockFragilityReport(
        js_divergence_90_to_5=jsd,
        top1_move_comfortable=top1_comf,
        top1_move_critical=top1_crit,
        top1_flipped=top1_flipped,
        expected_blunder_rate_comfortable=blunder_comf,
        expected_blunder_rate_critical=blunder_crit,
        blunder_rate_delta=delta,
        fragility_level=level,
    )


def build_player_coaching_profile(
    player_id: str,
    positions: Sequence[EvalPosition],
    *,
    style_encoder: PlayerStyleEncoder | None = None,
    eval_fn: EvalFn | None = None,
    move_wp_drops: Sequence[float | None] | None = None,
    blunder_types: Sequence[str | None] | None = None,
    eval_depth: int | None = 4,
    blunder_wp_cutoff: float = 0.20,
) -> PlayerCoachingProfile:
    n_total = len(positions)
    if move_wp_drops is not None and len(move_wp_drops) != n_total:
        raise ValueError(
            f"move_wp_drops length {len(move_wp_drops)} != positions length {n_total}"
        )
    if blunder_types is not None and len(blunder_types) != n_total:
        raise ValueError(
            f"blunder_types length {len(blunder_types)} != positions length {n_total}"
        )

    encoder = PlayerStyleEncoder() if style_encoder is None else style_encoder
    if encoder.dim != STYLE_DIM:
        raise ValueError(f"style_encoder.dim {encoder.dim} != {STYLE_DIM}")

    if n_total == 0:
        return PlayerCoachingProfile(
            player_id=player_id,
            n_moves=0,
            style_vector=[0.0] * STYLE_DIM,
            blunder_rate=0.0,
            piece_drop_share=0.0,
            tactical_oversight_share=0.0,
            critical_clock_blunder_rate=0.0,
            phase_accuracy={},
            top_weaknesses=[],
        )

    move_stats = []
    n_blunders = 0
    n_piece_drops = 0
    n_tactical_oversights = 0
    n_critical = 0
    n_critical_blunders = 0
    phase_drops: dict[str, list[float]] = defaultdict(list)

    for idx, pos in enumerate(positions):
        wp_drop: float | None = None if move_wp_drops is None else move_wp_drops[idx]
        btype: str | None = None if blunder_types is None else blunder_types[idx]

        if wp_drop is None and eval_fn is not None and pos.target_move:
            board = chess.Board(pos.fen)
            base_cands = eval_fn(board, depth=eval_depth, multipv=1)
            if base_cands:
                best_wp = float(max(0.0, min(1.0, base_cands[0].wdl_expected)))
                move_wp, reply_eval = _eval_move_wp(board, pos.target_move, eval_fn, depth=eval_depth)
                wp_drop = max(0.0, best_wp - move_wp)
                if wp_drop > blunder_wp_cutoff and btype is None and reply_eval is not None:
                    btype = classify_blunder(board, pos.target_move, reply_eval)

        if wp_drop is not None:
            drop_val = max(0.0, min(1.0, float(wp_drop)))
            phase_drops[pos.phase].append(drop_val)
            is_blunder = drop_val > blunder_wp_cutoff
        else:
            is_blunder = False

        if is_blunder:
            n_blunders += 1
            if btype == "piece_drop":
                n_piece_drops += 1
            elif btype == "tactical_oversight":
                n_tactical_oversights += 1

        is_critical = pos.clock_band == "critical" or pos.under_30s is True
        if is_critical:
            n_critical += 1
            if is_blunder:
                n_critical_blunders += 1

        move_stats.append(
            extract_move_style_stats(
                pos,
                sf_wp_drop=wp_drop,
                is_piece_drop=(btype == "piece_drop"),
            )
        )

    summary, confidence = aggregate_player_style_stats(move_stats)
    style_vec = encoder.encode(summary, confidence=confidence).tolist()

    blunder_rate = float(n_blunders / n_total)
    piece_drop_share = float(n_piece_drops / n_blunders) if n_blunders > 0 else 0.0
    tactical_oversight_share = float(n_tactical_oversights / n_blunders) if n_blunders > 0 else 0.0
    critical_clock_blunder_rate = float(n_critical_blunders / n_critical) if n_critical > 0 else 0.0

    phase_accuracy = {
        phase: float(max(0.0, min(1.0, 1.0 - (sum(vals) / len(vals)))))
        for phase, vals in sorted(phase_drops.items())
        if vals
    }

    scored_weaknesses: list[tuple[float, str]] = []
    if n_critical > 0 and critical_clock_blunder_rate >= 0.20 and critical_clock_blunder_rate > blunder_rate + 0.05:
        scored_weaknesses.append(
            (
                critical_clock_blunder_rate,
                f"time_trouble_blunders: {critical_clock_blunder_rate:.0%} blunder rate in critical clock",
            )
        )
    if blunder_rate >= 0.05 and piece_drop_share >= 0.50:
        scored_weaknesses.append(
            (
                blunder_rate * piece_drop_share + 0.10,
                f"hanging_pieces: {piece_drop_share:.0%} of blunders are 1-ply piece drops",
            )
        )
    if blunder_rate >= 0.05 and tactical_oversight_share >= 0.50:
        scored_weaknesses.append(
            (
                blunder_rate * tactical_oversight_share + 0.10,
                f"tactical_oversights: {tactical_oversight_share:.0%} of blunders are multi-ply tactics",
            )
        )
    if phase_accuracy:
        weakest_phase, weakest_acc = min(phase_accuracy.items(), key=lambda kv: (kv[1], kv[0]))
        if weakest_acc < 0.88:
            scored_weaknesses.append(
                (
                    1.0 - weakest_acc,
                    f"{weakest_phase}_accuracy: lowest accuracy phase ({weakest_acc:.2f})",
                )
            )
    if blunder_rate >= 0.15:
        scored_weaknesses.append(
            (
                blunder_rate,
                f"high_blunder_rate: overall blunder rate {blunder_rate:.0%}",
            )
        )

    scored_weaknesses.sort(key=lambda item: (-item[0], item[1]))
    top_weaknesses = [text for _, text in scored_weaknesses[:4]]

    return PlayerCoachingProfile(
        player_id=player_id,
        n_moves=n_total,
        style_vector=[float(v) for v in style_vec],
        blunder_rate=blunder_rate,
        piece_drop_share=piece_drop_share,
        tactical_oversight_share=tactical_oversight_share,
        critical_clock_blunder_rate=critical_clock_blunder_rate,
        phase_accuracy=phase_accuracy,
        top_weaknesses=top_weaknesses,
    )
