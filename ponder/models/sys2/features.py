from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import chess
import chess.engine
import numpy as np

from ponder.eval.forensics import (
    CandidateEval,
    MoveAnnotation,
    classify_blunder,
    classify_candidates,
    clip_cp,
    score_to_win_prob,
)
from ponder.eval.metrics import validate_move_probs, validate_wdl
from ponder.schema import EvalPosition, Prediction

MAX_CANDIDATES: int = 16
# 4 total-node snapshots across root_moves=top16 (~10/100/1k/4k per candidate).
HORIZONS: tuple[int, ...] = (160, 1600, 16000, 60000)
NUM_HORIZONS: int = len(HORIZONS)
CAND_FEAT_DIM: int = 36
CTX_FEAT_DIM: int = 32

PHASES: tuple[str, ...] = ("opening", "middlegame", "endgame")
SPEEDS: tuple[str, ...] = (
    "bullet",
    "blitz",
    "rapid_10_0",
    "rapid_15_10",
    "rapid_other",
    "classical",
)

_PHASE_INDEX: dict[str, int] = {p: i for i, p in enumerate(PHASES)}
_SPEED_INDEX: dict[str, int] = {s: i for i, s in enumerate(SPEEDS)}

_LOG_PROB_FLOOR: float = -12.0
_DEFAULT_WDL: tuple[float, float, float] = (0.33, 0.34, 0.33)
# Standard material scale; king is 0 so moved_piece_val / 9 stays in [0, 1].
_MATERIAL_VALUES: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


@dataclass(slots=True, frozen=True)
class MultiHorizonResult:
    horizon_evals: dict[int, list[CandidateEval]]
    annotations: dict[str, MoveAnnotation]
    blunder_types: dict[str, str]


@dataclass(slots=True)
class Sys2Example:
    candidate_moves: tuple[str, ...]
    cand_mask: np.ndarray
    prior_probs: np.ndarray
    cand_feats: np.ndarray
    ctx_feats: np.ndarray
    move_classes: tuple[str, ...] | None = None
    cpls: np.ndarray | None = None
    blunder_types: tuple[str, ...] | None = None
    target_idx: int = -1


def _info_to_candidate_eval(info: Mapping[str, object], turn: chess.Color) -> CandidateEval | None:
    pv = info.get("pv")
    score = info.get("score")
    if not pv or score is None:
        return None
    pv_moves = tuple(mv.uci() for mv in pv)  # type: ignore[union-attr]
    pov_score = score.pov(turn)  # type: ignore[union-attr]
    if pov_score.is_mate():
        mate = pov_score.mate()
        cp = None
    else:
        mate = None
        cp = pov_score.score()
    pov_wdl = info.get("wdl")
    if pov_wdl is not None:
        wdl_exp = float(pov_wdl.pov(turn).expectation())  # type: ignore[union-attr]
    else:
        wdl_exp = score_to_win_prob(cp, mate)
    return CandidateEval(
        move_uci=pv_moves[0],
        cp=cp,
        mate=mate,
        wdl_expected=wdl_exp,
        pv=pv_moves,
    )


def _sort_candidate_evals(evals: Sequence[CandidateEval]) -> list[CandidateEval]:
    return sorted(
        evals,
        key=lambda c: (-c.wdl_expected, -clip_cp(c.cp, c.mate), c.move_uci),
    )


def _blunder_type_from_pv(
    board: chess.Board,
    move_uci: str,
    cand: CandidateEval | None,
) -> str | None:
    if cand is None or len(cand.pv) < 2:
        return None
    mv = chess.Move.from_uci(move_uci)
    reply_mv = chess.Move.from_uci(cand.pv[1])
    board_after = board.copy(stack=False)
    if mv not in board_after.legal_moves:
        return None
    board_after.push(mv)
    if reply_mv not in board_after.legal_moves:
        return None
    reply_eval = CandidateEval(
        move_uci=cand.pv[1],
        cp=cand.cp,
        mate=cand.mate,
        wdl_expected=1.0 - cand.wdl_expected,
        pv=cand.pv[1:],
    )
    return classify_blunder(board, mv, reply_eval)


class MultiHorizonStockfish:
    def __init__(
        self,
        engine_path: str | Path = "stockfish",
        *,
        horizons: Sequence[int] = HORIZONS,
        threads: int = 1,
        hash_mb: int = 32,
    ) -> None:
        parsed = tuple(int(h) for h in horizons)
        if not parsed:
            raise ValueError("horizons must not be empty")
        if any(h < 1 for h in parsed):
            raise ValueError(f"all horizons must be >= 1, got {parsed!r}")
        if list(parsed) != sorted(set(parsed)):
            raise ValueError(f"horizons must be strictly increasing, got {parsed!r}")
        self._horizons: tuple[int, ...] = parsed
        self._engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
        config: dict[str, int | bool] = {"Threads": threads, "Hash": hash_mb}
        if "UCI_ShowWDL" in self._engine.options:
            config["UCI_ShowWDL"] = True
        self._engine.configure(config)

    @property
    def horizons(self) -> tuple[int, ...]:
        return self._horizons

    def __enter__(self) -> MultiHorizonStockfish:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._engine.quit()

    def evaluate(
        self,
        board: chess.Board,
        candidate_moves: Sequence[str | chess.Move] | None = None,
        *,
        horizons: Sequence[int] | None = None,
        classify_blunders: bool = True,
        blunder_reply_nodes: int = 15000,
    ) -> MultiHorizonResult:
        active_horizons = self._horizons if horizons is None else tuple(int(h) for h in horizons)
        if not active_horizons:
            raise ValueError("horizons must not be empty")
        if any(h < 1 for h in active_horizons):
            raise ValueError(f"all horizons must be >= 1, got {active_horizons!r}")
        if list(active_horizons) != sorted(set(active_horizons)):
            raise ValueError(f"horizons must be strictly increasing, got {active_horizons!r}")

        legal_set = {mv.uci(): mv for mv in board.legal_moves}
        if not legal_set:
            return MultiHorizonResult(horizon_evals={}, annotations={}, blunder_types={})

        if candidate_moves is None:
            root_moves = list(board.legal_moves)[:MAX_CANDIDATES]
        else:
            root_moves = []
            seen: set[str] = set()
            for item in candidate_moves:
                uci = item.uci() if isinstance(item, chess.Move) else str(item)
                if uci in seen:
                    continue
                if uci not in legal_set:
                    raise ValueError(f"illegal candidate move {uci!r} for board {board.fen()!r}")
                seen.add(uci)
                root_moves.append(legal_set[uci])

        if not root_moves:
            return MultiHorizonResult(horizon_evals={}, annotations={}, blunder_types={})

        eff_pv = len(root_moves)
        root_ucis = [mv.uci() for mv in root_moves]
        max_nodes = active_horizons[-1]
        turn = board.turn

        latest: dict[str, CandidateEval] = {}
        snapshots: dict[int, dict[str, CandidateEval]] = {}
        next_h_idx = 0

        with self._engine.analysis(
            board,
            chess.engine.Limit(nodes=max_nodes),
            multipv=eff_pv,
            root_moves=root_moves,
        ) as analysis:
            for info in analysis:
                is_bound = bool(info.get("lowerbound") or info.get("upperbound"))
                cand = _info_to_candidate_eval(info, turn)
                if cand is not None and (not is_bound or cand.move_uci not in latest):
                    latest[cand.move_uci] = cand

                # Snapshot at the end of a full multipv sweep so all candidates come from a
                # consistent iteration rather than mixing two depths mid-sweep.
                mpv = info.get("multipv", 1 if eff_pv == 1 else None)
                nodes = int(info.get("nodes", 0))
                if mpv == eff_pv and not is_bound and len(latest) == eff_pv:
                    while next_h_idx < len(active_horizons) and nodes >= active_horizons[next_h_idx]:
                        snapshots[active_horizons[next_h_idx]] = dict(latest)
                        next_h_idx += 1

            for info in analysis.multipv:
                cand = _info_to_candidate_eval(info, turn)
                if cand is not None:
                    latest[cand.move_uci] = cand

        for h in active_horizons:
            if h not in snapshots and latest:
                snapshots[h] = dict(latest)

        horizon_evals: dict[int, list[CandidateEval]] = {}
        for h in active_horizons:
            snap = snapshots.get(h)
            if not snap:
                continue
            filled = dict(snap)
            missing = [u for u in root_ucis if u not in filled]
            if missing:
                worst = min(
                    filled.values(),
                    key=lambda c: (c.wdl_expected, clip_cp(c.cp, c.mate)),
                )
                for u in missing:
                    filled[u] = CandidateEval(
                        move_uci=u,
                        cp=worst.cp,
                        mate=worst.mate,
                        wdl_expected=worst.wdl_expected,
                        pv=(u,),
                    )
            horizon_evals[h] = _sort_candidate_evals(list(filled.values()))

        if not horizon_evals:
            return MultiHorizonResult(horizon_evals={}, annotations={}, blunder_types={})

        deep_h = max(horizon_evals)
        deep_cands = horizon_evals[deep_h]
        annotations = classify_candidates(deep_cands)

        blunder_types: dict[str, str] = {}
        if classify_blunders:
            cand_by_uci = {c.move_uci: c for c in deep_cands}
            for uci, ann in annotations.items():
                if ann.move_class != "blunder":
                    continue
                btype = _blunder_type_from_pv(board, uci, cand_by_uci.get(uci))
                if btype is not None:
                    blunder_types[uci] = btype
                    continue
                if blunder_reply_nodes > 0:
                    blunder_types[uci] = self._classify_blunder_fallback(
                        board, uci, nodes=blunder_reply_nodes
                    )
                else:
                    blunder_types[uci] = "tactical_oversight"

        return MultiHorizonResult(
            horizon_evals=horizon_evals,
            annotations=annotations,
            blunder_types=blunder_types,
        )

    def _classify_blunder_fallback(
        self,
        board: chess.Board,
        move_uci: str,
        *,
        nodes: int,
    ) -> str:
        mv = chess.Move.from_uci(move_uci)
        board_after = board.copy(stack=False)
        board_after.push(mv)
        if board_after.legal_moves.count() == 0:
            return "tactical_oversight"
        raw = self._engine.analyse(
            board_after,
            chess.engine.Limit(nodes=nodes),
            multipv=1,
        )
        info = raw[0] if isinstance(raw, list) else raw
        reply = _info_to_candidate_eval(info, board_after.turn)
        if reply is None:
            return "tactical_oversight"
        return classify_blunder(board, mv, reply)


def _extract_horizon_slot_map(
    sf_horizon_evals: MultiHorizonResult | Mapping[int, Sequence[CandidateEval]] | None,
    horizons: tuple[int, ...],
) -> tuple[
    dict[int, dict[str, CandidateEval]],
    dict[str, MoveAnnotation] | None,
    dict[str, str] | None,
]:
    if sf_horizon_evals is None:
        return {}, None, None
    if isinstance(sf_horizon_evals, MultiHorizonResult):
        raw_map = sf_horizon_evals.horizon_evals
        pre_ann = sf_horizon_evals.annotations or None
        pre_bt = sf_horizon_evals.blunder_types
    else:
        raw_map = sf_horizon_evals
        pre_ann = None
        pre_bt = None

    by_slot: dict[int, dict[str, CandidateEval]] = {}
    for slot_idx, h in enumerate(horizons):
        evals = raw_map.get(h)
        if not evals:
            continue
        by_slot[slot_idx] = {c.move_uci: c for c in evals}
    return by_slot, pre_ann, pre_bt


def extract_candidate_features(
    pos: EvalPosition,
    pred: Prediction,
    sf_horizon_evals: MultiHorizonResult | Mapping[int, Sequence[CandidateEval]] | None = None,
    max_candidates: int = MAX_CANDIDATES,
    *,
    horizons: tuple[int, ...] = HORIZONS,
) -> Sys2Example:
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")
    if len(horizons) > NUM_HORIZONS:
        raise ValueError(f"at most {NUM_HORIZONS} horizons are supported, got {len(horizons)}")

    board = chess.Board(pos.fen)
    legal_count = board.legal_moves.count()

    cand_mask = np.zeros(max_candidates, dtype=np.bool_)
    prior_probs = np.zeros(max_candidates, dtype=np.float32)
    cand_feats = np.zeros((max_candidates, CAND_FEAT_DIM), dtype=np.float32)
    ctx_feats = np.zeros(CTX_FEAT_DIM, dtype=np.float32)

    probs: dict[str, float] = {}
    if pred.move_probs and legal_count > 0:
        probs = validate_move_probs(pos.fen, pred.move_probs)

    ranked_all = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    top_items = ranked_all[:max_candidates]
    candidate_moves = tuple(uci for uci, _ in top_items)
    n_cands = len(candidate_moves)

    if n_cands > 0:
        cand_mask[:n_cands] = True
        top_p = [float(p) for _, p in top_items]
        prior_probs[:n_cands] = np.asarray(top_p, dtype=np.float32)
        top1_p = top_p[0]
        log_legal = math.log1p(legal_count) / 4.0
        us = board.turn
        opp = not us

        cum_prob = 0.0
        for k, (uci, p0) in enumerate(zip(candidate_moves, top_p, strict=True)):
            cum_prob += p0
            log_p0 = max(_LOG_PROB_FLOOR, math.log(p0)) if p0 > 0.0 else _LOG_PROB_FLOOR
            rank_norm = (k / (n_cands - 1)) if n_cands > 1 else 0.0
            next_p = top_p[k + 1] if (k + 1) < n_cands else 0.0

            cand_feats[k, 0] = log_p0
            cand_feats[k, 1] = p0
            cand_feats[k, 2] = rank_norm
            cand_feats[k, 3] = 1.0 if k == 0 else 0.0
            cand_feats[k, 4] = p0 - top1_p
            cand_feats[k, 5] = p0 - next_p
            cand_feats[k, 6] = cum_prob
            cand_feats[k, 7] = log_legal

            mv = chess.Move.from_uci(uci)
            is_cap = board.is_capture(mv)
            is_ep = board.is_en_passant(mv)
            is_castle = board.is_castling(mv)
            moved_piece = board.piece_at(mv.from_square)
            moved_val = _MATERIAL_VALUES[moved_piece.piece_type] if moved_piece is not None else 0.0
            if is_ep:
                cap_val = _MATERIAL_VALUES[chess.PAWN]
            elif is_cap:
                cap_piece = board.piece_at(mv.to_square)
                cap_val = _MATERIAL_VALUES[cap_piece.piece_type] if cap_piece is not None else 0.0
            else:
                cap_val = 0.0

            # Push once to query post-move check status and attack/defense on destination square.
            board.push(mv)
            is_chk = board.is_check()
            dest_attacked = board.is_attacked_by(opp, mv.to_square)
            dest_defended = board.is_attacked_by(us, mv.to_square)
            board.pop()

            cand_feats[k, 8] = 1.0 if is_cap else 0.0
            cand_feats[k, 9] = 1.0 if is_chk else 0.0
            cand_feats[k, 10] = 1.0 if mv.promotion is not None else 0.0
            cand_feats[k, 11] = 1.0 if is_castle else 0.0
            cand_feats[k, 12] = moved_val / 9.0
            cand_feats[k, 13] = cap_val / 9.0
            cand_feats[k, 14] = 1.0 if dest_attacked else 0.0
            cand_feats[k, 15] = 1.0 if dest_defended else 0.0

    # Horizon features [16..31] and deltas [32..35].
    slot_evals, pre_ann, pre_bt = _extract_horizon_slot_map(sf_horizon_evals, horizons)
    has_horizon = [False] * NUM_HORIZONS
    best_uci_by_slot: list[str | None] = [None] * NUM_HORIZONS
    deepest_slot: int | None = None

    if n_cands > 0 and slot_evals:
        for slot_idx in range(NUM_HORIZONS):
            eval_map = slot_evals.get(slot_idx)
            if not eval_map:
                continue
            cand_entries: list[CandidateEval] = []
            present_evals = [eval_map[u] for u in candidate_moves if u in eval_map]
            if not present_evals:
                continue
            worst = min(
                present_evals,
                key=lambda c: (c.wdl_expected, clip_cp(c.cp, c.mate)),
            )
            for u in candidate_moves:
                if u in eval_map:
                    cand_entries.append(eval_map[u])
                else:
                    cand_entries.append(
                        CandidateEval(
                            move_uci=u,
                            cp=worst.cp,
                            mate=worst.mate,
                            wdl_expected=worst.wdl_expected,
                            pv=(u,),
                        )
                    )

            best = max(
                cand_entries,
                key=lambda c: (c.wdl_expected, clip_cp(c.cp, c.mate)),
            )
            best_wp = float(best.wdl_expected)
            best_cp = clip_cp(best.cp, best.mate)
            has_horizon[slot_idx] = True
            best_uci_by_slot[slot_idx] = best.move_uci
            deepest_slot = slot_idx

            base = 16 + 4 * slot_idx
            for k, (u, ce) in enumerate(zip(candidate_moves, cand_entries, strict=True)):
                wp = float(ce.wdl_expected)
                wp_drop = max(0.0, best_wp - wp)
                cp_drop = max(0.0, best_cp - clip_cp(ce.cp, ce.mate))
                cand_feats[k, base] = wp
                cand_feats[k, base + 1] = wp_drop
                cand_feats[k, base + 2] = min(cp_drop, 1000.0) / 500.0
                cand_feats[k, base + 3] = 1.0 if u == best.move_uci else 0.0

        flips = 0
        for pair_idx in range(NUM_HORIZONS - 1):
            if has_horizon[pair_idx] and has_horizon[pair_idx + 1]:
                wp_a = cand_feats[:n_cands, 16 + 4 * pair_idx]
                wp_b = cand_feats[:n_cands, 16 + 4 * (pair_idx + 1)]
                cand_feats[:n_cands, 32 + pair_idx] = wp_b - wp_a
                if best_uci_by_slot[pair_idx] != best_uci_by_slot[pair_idx + 1]:
                    flips += 1
        cand_feats[:n_cands, 35] = flips / 3.0

    # Context features [0..31].
    ctx_feats[0] = (float(pos.self_elo) - 1600.0) / 600.0
    ctx_feats[1] = (float(pos.opp_elo) - 1600.0) / 600.0
    ctx_feats[2] = (float(pos.self_elo) - float(pos.opp_elo)) / 400.0
    ctx_feats[3] = math.log1p(max(0, int(pos.tc_base))) / 8.0
    ctx_feats[4] = math.log1p(max(0, int(pos.tc_inc))) / 4.0

    tc_denom = max(float(pos.tc_base), 1.0)
    if pos.self_clock_before is not None:
        self_clk = max(0.0, float(pos.self_clock_before))
        ctx_feats[5] = self_clk / tc_denom
        ctx_feats[7] = math.log1p(self_clk) / 8.0
    else:
        ctx_feats[5] = 0.5
        ctx_feats[7] = 0.5

    if pos.opp_clock_before is not None:
        ctx_feats[6] = max(0.0, float(pos.opp_clock_before)) / tc_denom
    else:
        ctx_feats[6] = 0.5

    ctx_feats[8] = 1.0 if pos.under_30s else 0.0
    ctx_feats[9] = min(max(int(pos.ply), 0), 120) / 120.0

    phase_idx = _PHASE_INDEX.get(pos.phase)
    if phase_idx is None:
        raise ValueError(f"unknown phase {pos.phase!r}; expected one of {PHASES}")
    ctx_feats[10 + phase_idx] = 1.0

    speed_idx = _SPEED_INDEX.get(pos.speed)
    if speed_idx is None:
        raise ValueError(f"unknown speed {pos.speed!r}; expected one of {SPEEDS}")
    ctx_feats[13 + speed_idx] = 1.0

    if probs:
        entropy = -sum(p * math.log(p) for p in probs.values() if p > 0.0)
        top1_all = ranked_all[0][1]
        top2_all = ranked_all[1][1] if len(ranked_all) >= 2 else 0.0
        ctx_feats[19] = entropy / 3.0
        ctx_feats[20] = top1_all
        ctx_feats[21] = top1_all - top2_all

    if pred.wdl is not None:
        w, d, l = validate_wdl(pred.wdl)
        ctx_feats[22] = w
        ctx_feats[23] = d
        ctx_feats[24] = l
        ctx_feats[27] = 1.0
    else:
        ctx_feats[22] = _DEFAULT_WDL[0]
        ctx_feats[23] = _DEFAULT_WDL[1]
        ctx_feats[24] = _DEFAULT_WDL[2]
        ctx_feats[27] = 0.0

    if pred.think_s is not None:
        ctx_feats[25] = math.log1p(max(float(pred.think_s), 0.0)) / 4.0
        ctx_feats[26] = 1.0
    else:
        ctx_feats[25] = 0.0
        ctx_feats[26] = 0.0

    for slot_idx in range(NUM_HORIZONS):
        ctx_feats[28 + slot_idx] = 1.0 if has_horizon[slot_idx] else 0.0

    # Deepest-horizon 6-class labels, CPLs, and blunder types.
    move_classes: tuple[str, ...] | None = None
    cpls: np.ndarray | None = None
    blunder_types: tuple[str, ...] | None = None

    if n_cands > 0 and deepest_slot is not None:
        deep_map = slot_evals[deepest_slot]
        present_deep = [deep_map[u] for u in candidate_moves if u in deep_map]
        worst_deep = min(
            present_deep,
            key=lambda c: (c.wdl_expected, clip_cp(c.cp, c.mate)),
        )
        deep_list = [
            deep_map[u]
            if u in deep_map
            else CandidateEval(
                move_uci=u,
                cp=worst_deep.cp,
                mate=worst_deep.mate,
                wdl_expected=worst_deep.wdl_expected,
                pv=(u,),
            )
            for u in candidate_moves
        ]
        if pre_ann is not None and all(u in pre_ann for u in candidate_moves):
            ann_map = pre_ann
        else:
            ann_map = classify_candidates(deep_list)

        cls_list = [""] * max_candidates
        cpl_arr = np.zeros(max_candidates, dtype=np.float32)
        bt_list = [""] * max_candidates

        for k, u in enumerate(candidate_moves):
            ann = ann_map[u]
            cls_list[k] = ann.move_class
            cpl_arr[k] = float(ann.cpl)
            if ann.move_class == "blunder":
                if pre_bt is not None and u in pre_bt:
                    bt_list[k] = pre_bt[u]
                else:
                    inferred = _blunder_type_from_pv(board, u, deep_map.get(u))
                    bt_list[k] = inferred if inferred is not None else "tactical_oversight"

        move_classes = tuple(cls_list)
        cpls = cpl_arr
        blunder_types = tuple(bt_list)

    if pos.target_resign or not pos.target_move:
        target_idx = -1
    else:
        try:
            target_idx = candidate_moves.index(pos.target_move)
        except ValueError:
            target_idx = -1

    return Sys2Example(
        candidate_moves=candidate_moves,
        cand_mask=cand_mask,
        prior_probs=prior_probs,
        cand_feats=cand_feats,
        ctx_feats=ctx_feats,
        move_classes=move_classes,
        cpls=cpls,
        blunder_types=blunder_types,
        target_idx=target_idx,
    )


def apply_horizon_mask(
    cand_feats: np.ndarray,
    ctx_feats: np.ndarray,
    keep_horizons: tuple[bool, bool, bool, bool],
) -> tuple[np.ndarray, np.ndarray]:
    if len(keep_horizons) != NUM_HORIZONS:
        raise ValueError(f"keep_horizons must have length {NUM_HORIZONS}, got {len(keep_horizons)}")

    cf = np.array(cand_feats, dtype=np.float32, copy=True)
    xf = np.array(ctx_feats, dtype=np.float32, copy=True)

    if cf.ndim < 2 or cf.shape[-1] != CAND_FEAT_DIM:
        raise ValueError(
            f"cand_feats must have shape (..., K, {CAND_FEAT_DIM}), got {cf.shape}"
        )
    if xf.ndim < 1 or xf.shape[-1] != CTX_FEAT_DIM:
        raise ValueError(
            f"ctx_feats must have shape (..., {CTX_FEAT_DIM}), got {xf.shape}"
        )
    if cf.shape[:-2] != xf.shape[:-1]:
        raise ValueError(
            f"batch shape mismatch: cand_feats {cf.shape[:-2]} vs ctx_feats {xf.shape[:-1]}"
        )

    keep_arr = np.asarray([bool(v) for v in keep_horizons], dtype=np.bool_)
    eff_has = (xf[..., 28:32] > 0.5) & keep_arr
    xf[..., 28:32] = eff_has.astype(np.float32)

    for slot_idx in range(NUM_HORIZONS):
        base = 16 + 4 * slot_idx
        keep_slot = eff_has[..., slot_idx][..., None, None]
        cf[..., base : base + 4] = np.where(keep_slot, cf[..., base : base + 4], 0.0)

    valid_cand = np.any(cf[..., :16] != 0.0, axis=-1)
    flips = np.zeros(cf.shape[:-2], dtype=np.float32)
    for pair_idx in range(NUM_HORIZONS - 1):
        both = eff_has[..., pair_idx] & eff_has[..., pair_idx + 1]
        wp_a = cf[..., 16 + 4 * pair_idx]
        wp_b = cf[..., 16 + 4 * (pair_idx + 1)]
        cf[..., 32 + pair_idx] = np.where(both[..., None] & valid_cand, wp_b - wp_a, 0.0)

        best_a = cf[..., 16 + 4 * pair_idx + 3]
        best_b = cf[..., 16 + 4 * (pair_idx + 1) + 3]
        changed = np.any(np.abs(best_b - best_a) > 0.5, axis=-1)
        flips = flips + (both & changed).astype(np.float32)

    cf[..., 35] = np.where(valid_cand, (flips / 3.0)[..., None], 0.0)
    return cf, xf
