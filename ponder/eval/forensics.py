from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import chess
import chess.engine
import numpy as np

from ponder.eval.metrics import validate_move_probs
from ponder.schema import EvalPosition, Prediction, clock_bucket, compute_think_times

MOVE_CLASSES: tuple[str, ...] = (
    "best",
    "excellent",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
)

# Expected-score drop cutoffs (in [0, 1] win-probability units) for the 6 move classes.
CLASS_WP_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("best", 0.005),
    ("excellent", 0.02),
    ("good", 0.05),
    ("inaccuracy", 0.10),
    ("mistake", 0.20),
)

_LICHESS_CP_SCALE = 0.00368208
_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


@dataclass(slots=True, frozen=True)
class CandidateEval:
    move_uci: str
    cp: int | None
    mate: int | None
    wdl_expected: float
    pv: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class MoveAnnotation:
    move_uci: str
    move_class: str
    wp_drop: float
    cpl: float
    cp_clipped: float
    wdl_expected: float


@dataclass(slots=True, frozen=True)
class MhpdResult:
    alpha: float
    empirical_coverage: float
    expected_coverage: float
    signed_error_pp: float
    abs_error_pp: float
    mean_shell_size: float
    n_positions: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "alpha": self.alpha,
            "empirical_coverage": self.empirical_coverage,
            "expected_coverage": self.expected_coverage,
            "signed_error_pp": self.signed_error_pp,
            "abs_error_pp": self.abs_error_pp,
            "mean_shell_size": self.mean_shell_size,
            "n_positions": self.n_positions,
        }


class UciEvaluator(Protocol):
    def evaluate(
        self,
        board: chess.Board,
        *,
        nodes: int,
        multipv: int = 1,
    ) -> list[CandidateEval]: ...


def cp_to_win_prob(cp: float) -> float:
    x = max(-4000.0, min(4000.0, float(cp)))
    return 1.0 / (1.0 + math.exp(-_LICHESS_CP_SCALE * x))


def score_to_win_prob(cp: int | None, mate: int | None) -> float:
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    if cp is None:
        raise ValueError("either cp or mate must be provided")
    return cp_to_win_prob(float(cp))


def clip_cp(cp: int | None, mate: int | None, *, limit: float = 1000.0) -> float:
    if mate is not None:
        return float(limit) if mate > 0 else -float(limit)
    if cp is None:
        raise ValueError("either cp or mate must be provided")
    return max(-float(limit), min(float(limit), float(cp)))


class StockfishEvaluator:
    def __init__(
        self,
        engine_path: str | Path = "stockfish",
        *,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
        config: dict[str, int | bool] = {"Threads": threads, "Hash": hash_mb}
        if "UCI_ShowWDL" in self._engine.options:
            config["UCI_ShowWDL"] = True
        self._engine.configure(config)

    def __enter__(self) -> StockfishEvaluator:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._engine.quit()

    def evaluate(
        self,
        board: chess.Board,
        *,
        nodes: int,
        multipv: int = 1,
    ) -> list[CandidateEval]:
        if nodes < 1:
            raise ValueError(f"nodes must be >= 1, got {nodes}")
        if multipv < 1:
            raise ValueError(f"multipv must be >= 1, got {multipv}")
        legal_count = board.legal_moves.count()
        if legal_count == 0:
            return []
        effective_pv = min(multipv, legal_count)
        raw = self._engine.analyse(
            board,
            chess.engine.Limit(nodes=nodes),
            multipv=effective_pv,
        )
        infos = [raw] if isinstance(raw, dict) else list(raw)
        out: list[CandidateEval] = []
        for info in infos:
            pv_moves = tuple(mv.uci() for mv in info.get("pv", ()))
            if not pv_moves:
                continue
            pov_score = info["score"].pov(board.turn)
            if pov_score.is_mate():
                mate = pov_score.mate()
                cp = None
            else:
                mate = None
                cp = pov_score.score()
            pov_wdl = info.get("wdl")
            if pov_wdl is not None:
                wdl_exp = float(pov_wdl.pov(board.turn).expectation())
            else:
                wdl_exp = score_to_win_prob(cp, mate)
            out.append(
                CandidateEval(
                    move_uci=pv_moves[0],
                    cp=cp,
                    mate=mate,
                    wdl_expected=wdl_exp,
                    pv=pv_moves,
                )
            )
        return out


def mhpd_error(
    positions: Sequence[EvalPosition],
    predictions: Sequence[Prediction],
    *,
    alpha: float = 0.80,
    tol: float = 1e-3,
) -> MhpdResult:
    if len(positions) != len(predictions):
        raise ValueError(
            f"positions length {len(positions)} != predictions length {len(predictions)}"
        )
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")

    hits = 0.0
    expected_sum = 0.0
    shell_size_sum = 0
    count = 0

    for pos, pred in zip(positions, predictions, strict=True):
        if not pos.target_move:
            continue
        probs = validate_move_probs(pos.fen, pred.move_probs, tol=tol)
        ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
        shell: set[str] = set()
        mass = 0.0
        for uci, p in ordered:
            shell.add(uci)
            mass += p
            if mass >= alpha - 1e-12:
                break
        if pos.target_move in shell:
            hits += 1.0
        expected_sum += mass
        shell_size_sum += len(shell)
        count += 1

    if count == 0:
        raise ValueError("no non-terminal move positions available for mHPD computation")

    empirical = hits / count
    expected = expected_sum / count
    signed_pp = 100.0 * (empirical - expected)
    return MhpdResult(
        alpha=alpha,
        empirical_coverage=empirical,
        expected_coverage=expected,
        signed_error_pp=signed_pp,
        abs_error_pp=abs(signed_pp),
        mean_shell_size=shell_size_sum / count,
        n_positions=count,
    )


def classify_move(
    best_wp: float,
    move_wp: float,
    *,
    is_best_move: bool = False,
) -> str:
    if is_best_move:
        return "best"
    drop = max(0.0, float(best_wp) - float(move_wp))
    for label, cutoff in CLASS_WP_THRESHOLDS:
        if drop <= cutoff:
            return label
    return "blunder"


def compute_cpl(
    best_eval: CandidateEval,
    move_eval: CandidateEval,
    *,
    clip_limit: float = 1000.0,
) -> float:
    best_cp = clip_cp(best_eval.cp, best_eval.mate, limit=clip_limit)
    move_cp = clip_cp(move_eval.cp, move_eval.mate, limit=clip_limit)
    return max(0.0, best_cp - move_cp)


def classify_candidates(
    candidates: Sequence[CandidateEval],
    *,
    clip_limit: float = 1000.0,
) -> dict[str, MoveAnnotation]:
    if not candidates:
        raise ValueError("candidates must not be empty")
    best = max(
        candidates,
        key=lambda c: (c.wdl_expected, clip_cp(c.cp, c.mate, limit=clip_limit)),
    )
    best_cp = clip_cp(best.cp, best.mate, limit=clip_limit)
    out: dict[str, MoveAnnotation] = {}
    for cand in candidates:
        cp_c = clip_cp(cand.cp, cand.mate, limit=clip_limit)
        drop = max(0.0, best.wdl_expected - cand.wdl_expected)
        cpl = max(0.0, best_cp - cp_c)
        label = classify_move(
            best.wdl_expected,
            cand.wdl_expected,
            is_best_move=(cand.move_uci == best.move_uci),
        )
        out[cand.move_uci] = MoveAnnotation(
            move_uci=cand.move_uci,
            move_class=label,
            wp_drop=drop,
            cpl=cpl,
            cp_clipped=cp_c,
            wdl_expected=cand.wdl_expected,
        )
    return out


def expected_class_distribution(
    move_probs: Mapping[str, float],
    move_classes: Mapping[str, str],
) -> dict[str, float]:
    dist = {c: 0.0 for c in MOVE_CLASSES}
    total = 0.0
    for uci, p in move_probs.items():
        cls = move_classes.get(uci)
        if cls is None:
            raise ValueError(f"missing move class for legal move {uci!r}")
        if cls not in dist:
            raise ValueError(f"unknown move class {cls!r}")
        val = float(p)
        dist[cls] += val
        total += val
    if total > 0.0:
        dist = {c: v / total for c, v in dist.items()}
    return dist


def expected_cpls_by_class(
    positions_probs: Sequence[Mapping[str, float]],
    positions_classes: Sequence[Mapping[str, str]],
    positions_cpls: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    if not (len(positions_probs) == len(positions_classes) == len(positions_cpls)):
        raise ValueError("input sequences must have matching length")
    weighted_cpl = {c: 0.0 for c in MOVE_CLASSES}
    mass_by_class = {c: 0.0 for c in MOVE_CLASSES}
    for probs, classes, cpls in zip(positions_probs, positions_classes, positions_cpls, strict=True):
        for uci, p in probs.items():
            cls = classes[uci]
            val = float(p)
            weighted_cpl[cls] += val * float(cpls[uci])
            mass_by_class[cls] += val
    return {
        c: weighted_cpl[c] / mass_by_class[c]
        for c in MOVE_CLASSES
        if mass_by_class[c] > 0.0
    }


def _normalize_class_dist(raw: Mapping[str, float]) -> dict[str, float]:
    for key in raw:
        if key not in MOVE_CLASSES:
            raise ValueError(f"unknown move class {key!r}")
    dist = {c: float(raw.get(c, 0.0)) for c in MOVE_CLASSES}
    total = sum(dist.values())
    if total <= 0.0:
        raise ValueError("class distribution must have positive total mass")
    return {c: v / total for c, v in dist.items()}


def class_l1_error(
    human_classes: Sequence[str] | Mapping[str, float],
    model_expected_class_dist: Mapping[str, float] | Sequence[Mapping[str, float]],
) -> float:
    if isinstance(human_classes, Mapping):
        human_dist = _normalize_class_dist(human_classes)
    else:
        if not human_classes:
            raise ValueError("human_classes must not be empty")
        counts = {c: 0.0 for c in MOVE_CLASSES}
        for cls in human_classes:
            if cls not in counts:
                raise ValueError(f"unknown move class {cls!r}")
            counts[cls] += 1.0
        human_dist = _normalize_class_dist(counts)

    if isinstance(model_expected_class_dist, Mapping):
        model_dist = _normalize_class_dist(model_expected_class_dist)
    else:
        if not model_expected_class_dist:
            raise ValueError("model_expected_class_dist must not be empty")
        avg = {c: 0.0 for c in MOVE_CLASSES}
        for row in model_expected_class_dist:
            norm_row = _normalize_class_dist(row)
            for c in MOVE_CLASSES:
                avg[c] += norm_row[c]
        model_dist = _normalize_class_dist(avg)

    return 100.0 * sum(abs(human_dist[c] - model_dist[c]) for c in MOVE_CLASSES)


def _mean_cpl_value(val: float | Sequence[float]) -> float | None:
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    arr = [float(x) for x in val]
    return None if not arr else float(np.mean(arr))


def severity_mae(
    human_cpls_by_class: Mapping[str, float | Sequence[float]],
    model_expected_cpls_by_class: Mapping[str, float | Sequence[float]],
) -> float:
    diffs: list[float] = []
    for cls in MOVE_CLASSES:
        if cls not in human_cpls_by_class or cls not in model_expected_cpls_by_class:
            continue
        h_mean = _mean_cpl_value(human_cpls_by_class[cls])
        m_mean = _mean_cpl_value(model_expected_cpls_by_class[cls])
        if h_mean is None or m_mean is None:
            continue
        diffs.append(abs(h_mean - m_mean))
    if not diffs:
        raise ValueError("no shared move classes with valid CPL values")
    return float(np.mean(diffs))


def classify_blunder(
    board_before: chess.Board,
    blunder_move: chess.Move | str,
    reply_eval: CandidateEval,
) -> str:
    move = chess.Move.from_uci(blunder_move) if isinstance(blunder_move, str) else blunder_move
    board_after = board_before.copy(stack=False)
    if move not in board_after.legal_moves:
        raise ValueError(f"illegal blunder move {move.uci()!r} on board")
    board_after.push(move)

    reply = chess.Move.from_uci(reply_eval.move_uci)
    if reply not in board_after.legal_moves:
        raise ValueError(f"illegal engine reply {reply.uci()!r} after blunder")

    if not board_after.is_capture(reply):
        return "tactical_oversight"

    attacker = board_after.piece_at(reply.from_square)
    if attacker is None:
        return "tactical_oversight"
    attacker_val = _PIECE_VALUES[attacker.piece_type]

    if board_after.is_en_passant(reply):
        captured_val = _PIECE_VALUES[chess.PAWN]
    else:
        captured = board_after.piece_at(reply.to_square)
        if captured is None:
            return "tactical_oversight"
        captured_val = _PIECE_VALUES[captured.piece_type]

    if captured_val > attacker_val:
        return "piece_drop"

    # Check whether the blundering side has any legal recapture onto the capture square.
    board_after_reply = board_after.copy(stack=False)
    board_after_reply.push(reply)
    can_recapture = any(
        recap.to_square == reply.to_square for recap in board_after_reply.legal_moves
    )
    return "tactical_oversight" if can_recapture else "piece_drop"


def diagnose_blunder(
    board_before: chess.Board,
    blunder_move: chess.Move | str,
    evaluator: UciEvaluator,
    *,
    nodes: int = 30000,
) -> str:
    move = chess.Move.from_uci(blunder_move) if isinstance(blunder_move, str) else blunder_move
    board_after = board_before.copy(stack=False)
    if move not in board_after.legal_moves:
        raise ValueError(f"illegal blunder move {move.uci()!r} on board")
    board_after.push(move)
    replies = evaluator.evaluate(board_after, nodes=nodes, multipv=1)
    if not replies:
        return "tactical_oversight"
    return classify_blunder(board_before, move, replies[0])


def _synthesize_clock_prefix(
    ply: int,
    tc_base: int,
    self_clock: float,
    opp_clock: float,
) -> tuple[float, ...]:
    if ply == 0:
        return ()
    white_to_move = ply % 2 == 0
    white_final = self_clock if white_to_move else opp_clock
    black_final = opp_clock if white_to_move else self_clock

    white_plies = [i for i in range(ply) if i % 2 == 0]
    black_plies = [i for i in range(ply) if i % 2 == 1]

    clocks = [0.0] * ply
    base = float(tc_base)

    def _fill(indices: list[int], final_val: float) -> None:
        m = len(indices)
        if m == 0:
            return
        if m == 1:
            clocks[indices[0]] = final_val
            return
        for k, idx in enumerate(indices):
            clocks[idx] = base + (final_val - base) * (k / (m - 1))

    _fill(white_plies, white_final)
    _fill(black_plies, black_final)
    return tuple(clocks)


def inject_clock(
    positions: Sequence[EvalPosition],
    frac: float,
    *,
    opp_frac: float | None = None,
) -> list[EvalPosition]:
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"frac must lie in [0, 1], got {frac!r}")
    o_frac = frac if opp_frac is None else float(opp_frac)
    if not math.isfinite(o_frac) or o_frac < 0.0 or o_frac > 1.0:
        raise ValueError(f"opp_frac must lie in [0, 1], got {opp_frac!r}")

    out: list[EvalPosition] = []
    for pos in positions:
        new_self = float(pos.tc_base) * frac
        new_opp = float(pos.tc_base) * o_frac
        if pos.clocks_prefix:
            new_clocks = _synthesize_clock_prefix(
                len(pos.moves_prefix), pos.tc_base, new_self, new_opp
            )
            new_thinks = compute_think_times(new_clocks, pos.tc_base, pos.tc_inc)
        else:
            new_clocks = ()
            new_thinks = ()
        out.append(
            replace(
                pos,
                clocks_prefix=new_clocks,
                think_prefix=new_thinks,
                self_clock_before=new_self,
                opp_clock_before=new_opp,
                clock_band=clock_bucket(new_self, pos.tc_base),
                under_30s=new_self < 30.0,
            )
        )
    return out


def _derangement(n: int, rng: np.random.Generator) -> list[int]:
    if n <= 1:
        return list(range(n))
    for _ in range(128):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            return perm
    # Fallback cyclic shift guarantees no fixed points if rejection sampling is unlucky.
    shift = int(rng.integers(1, n))
    return [(i + shift) % n for i in range(n)]


def permute_clocks(
    positions: Sequence[EvalPosition],
    seed: int = 0,
) -> list[EvalPosition]:
    rng = np.random.default_rng(seed)
    by_speed: dict[str, list[int]] = defaultdict(list)
    for idx, pos in enumerate(positions):
        by_speed[pos.speed].append(idx)

    out = list(positions)
    for speed in sorted(by_speed.keys()):
        idxs = by_speed[speed]
        if len(idxs) <= 1:
            continue
        perm = _derangement(len(idxs), rng)
        for pos_slot, donor_slot in enumerate(perm):
            target_idx = idxs[pos_slot]
            donor_idx = idxs[donor_slot]
            pos = positions[target_idx]
            donor = positions[donor_idx]

            scale = float(pos.tc_base) / max(float(donor.tc_base), 1.0)
            new_self = (
                None if donor.self_clock_before is None else donor.self_clock_before * scale
            )
            new_opp = (
                None if donor.opp_clock_before is None else donor.opp_clock_before * scale
            )

            if pos.clocks_prefix and new_self is not None and new_opp is not None:
                if (
                    len(donor.clocks_prefix) == len(pos.moves_prefix)
                    and donor.tc_base == pos.tc_base
                    and donor.tc_inc == pos.tc_inc
                ):
                    new_clocks = donor.clocks_prefix
                    new_thinks = donor.think_prefix
                else:
                    new_clocks = _synthesize_clock_prefix(
                        len(pos.moves_prefix), pos.tc_base, new_self, new_opp
                    )
                    new_thinks = compute_think_times(new_clocks, pos.tc_base, pos.tc_inc)
            else:
                new_clocks = ()
                new_thinks = ()

            out[target_idx] = replace(
                pos,
                clocks_prefix=new_clocks,
                think_prefix=new_thinks,
                self_clock_before=new_self,
                opp_clock_before=new_opp,
                clock_band=None if new_self is None else clock_bucket(new_self, pos.tc_base),
                under_30s=None if new_self is None else (new_self < 30.0),
            )
    return out
