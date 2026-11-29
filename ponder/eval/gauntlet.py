from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import chess
import chess.engine
import numpy as np
from scipy.optimize import brentq
from scipy.stats import f as f_dist

from ponder.eval.metrics import validate_move_probs
from ponder.schema import (
    EvalPosition,
    Prediction,
    clock_bucket,
    coarse_speed,
    game_phase,
    speed_bucket,
)

DEFAULT_NODES_PER_MOVE = 30000
_ELO_LOG_SCALE = math.log(10.0) / 400.0
_MIN_THINK_S = 0.1


@dataclass(slots=True, frozen=True)
class GauntletRung:
    name: str
    nodes_per_move: int = DEFAULT_NODES_PER_MOVE
    skill: int | None = None
    random_prob: float = 0.0
    uci_elo: int | None = None
    anchor_elo: float | None = None

    def __post_init__(self) -> None:
        if self.nodes_per_move < 1:
            raise ValueError(f"nodes_per_move must be >= 1, got {self.nodes_per_move}")
        if not (0.0 <= self.random_prob <= 1.0):
            raise ValueError(f"random_prob must lie in [0, 1], got {self.random_prob}")
        if self.skill is None and self.uci_elo is None:
            raise ValueError(f"rung {self.name!r} must set either skill or uci_elo")
        if self.skill is not None and self.uci_elo is not None:
            raise ValueError(f"rung {self.name!r} cannot set both skill and uci_elo")

    @property
    def nominal_elo(self) -> float | None:
        if self.anchor_elo is not None:
            return float(self.anchor_elo)
        if self.uci_elo is not None:
            return float(self.uci_elo)
        return None


@dataclass(slots=True, frozen=True)
class TimeControl:
    name: str
    base: int
    inc: int

    def __post_init__(self) -> None:
        if self.base <= 0:
            raise ValueError(f"time control base must be > 0, got {self.base}")
        if self.inc < 0:
            raise ValueError(f"time control inc must be >= 0, got {self.inc}")


DEFAULT_RUNGS: tuple[GauntletRung, ...] = (
    GauntletRung(name="sk0_r50", skill=0, random_prob=0.50),
    GauntletRung(name="sk0_r30", skill=0, random_prob=0.30),
    GauntletRung(name="sk0_r15", skill=0, random_prob=0.15),
    GauntletRung(name="sk0_r07", skill=0, random_prob=0.07),
    GauntletRung(name="sk0", skill=0, random_prob=0.00),
    GauntletRung(name="elo_1320", uci_elo=1320),
    GauntletRung(name="elo_1500", uci_elo=1500),
    GauntletRung(name="elo_1700", uci_elo=1700),
    GauntletRung(name="elo_1900", uci_elo=1900),
    GauntletRung(name="elo_2100", uci_elo=2100),
    GauntletRung(name="elo_2300", uci_elo=2300),
    GauntletRung(name="elo_2500", uci_elo=2500),
    GauntletRung(name="elo_2700", uci_elo=2700),
    GauntletRung(name="elo_2900", uci_elo=2900),
)

DEFAULT_TIME_CONTROLS: tuple[TimeControl, ...] = (
    TimeControl(name="blitz_3_2", base=180, inc=2),
    TimeControl(name="rapid_10_0", base=600, inc=0),
    TimeControl(name="rapid_15_10", base=900, inc=10),
)


def load_gauntlet_config(
    path: str | Path,
) -> tuple[tuple[GauntletRung, ...], tuple[TimeControl, ...], int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = data["gauntlet"]
    nodes = int(cfg.get("nodes_per_move", DEFAULT_NODES_PER_MOVE))
    rungs = tuple(
        GauntletRung(
            name=str(row["name"]),
            nodes_per_move=int(row.get("nodes_per_move", nodes)),
            skill=None if "skill" not in row else int(row["skill"]),
            random_prob=float(row.get("random_prob", 0.0)),
            uci_elo=None if "uci_elo" not in row else int(row["uci_elo"]),
            anchor_elo=None if "anchor_elo" not in row else float(row["anchor_elo"]),
        )
        for row in cfg["rungs"]
    )
    tcs = tuple(
        TimeControl(
            name=str(row["name"]),
            base=int(row["base"]),
            inc=int(row["inc"]),
        )
        for row in cfg["time_controls"]
    )
    return rungs, tcs, nodes


class OpponentEngine(Protocol):
    def select_move(
        self,
        board: chess.Board,
        rung: GauntletRung,
        rng: np.random.Generator,
    ) -> chess.Move: ...


class ModelPolicy(Protocol):
    def predict(self, pos: EvalPosition) -> Prediction: ...


class OpponentClockPolicy(Protocol):
    def think_time(
        self,
        board: chess.Board,
        remaining_s: float,
        tc: TimeControl,
        ply: int,
        rng: np.random.Generator,
    ) -> float: ...


@dataclass(slots=True, frozen=True)
class FixedFractionClock:
    fraction: float = 0.025
    min_s: float = 0.2
    max_s: float = 30.0
    allow_flag: bool = False

    def think_time(
        self,
        board: chess.Board,
        remaining_s: float,
        tc: TimeControl,
        ply: int,
        rng: np.random.Generator,
    ) -> float:
        del board, tc, ply, rng
        raw = max(self.min_s, min(self.max_s, remaining_s * self.fraction))
        if not self.allow_flag:
            cap = max(_MIN_THINK_S, remaining_s - 0.5) if remaining_s > 0.6 else remaining_s * 0.25
            return max(_MIN_THINK_S, min(raw, cap))
        return max(_MIN_THINK_S, raw)


# Typical human opponent per-move pace in seconds by (coarse_speed, phase).
_HUMAN_PACE_TABLE: dict[tuple[str, str], float] = {
    ("bullet", "opening"): 0.8,
    ("bullet", "middlegame"): 1.6,
    ("bullet", "endgame"): 1.0,
    ("blitz", "opening"): 2.0,
    ("blitz", "middlegame"): 4.5,
    ("blitz", "endgame"): 2.5,
    ("rapid", "opening"): 5.0,
    ("rapid", "middlegame"): 13.0,
    ("rapid", "endgame"): 7.0,
    ("classical", "opening"): 12.0,
    ("classical", "middlegame"): 30.0,
    ("classical", "endgame"): 15.0,
}


@dataclass(slots=True, frozen=True)
class HumanPaceClock:
    allow_flag: bool = False
    jitter_std: float = 0.15

    def think_time(
        self,
        board: chess.Board,
        remaining_s: float,
        tc: TimeControl,
        ply: int,
        rng: np.random.Generator,
    ) -> float:
        cs = coarse_speed(speed_bucket(tc.base, tc.inc))
        ph = game_phase(board, ply)
        base_pace = _HUMAN_PACE_TABLE.get((cs, ph), 5.0)
        frac = max(0.05, min(1.0, remaining_s / max(float(tc.base), 1.0)))
        # Scale down smoothly under time pressure so opponent pace stays plausible.
        scaled = base_pace * (0.25 + 0.75 * math.sqrt(frac))
        if self.jitter_std > 0.0:
            scaled *= float(math.exp(rng.normal(0.0, self.jitter_std)))
        if not self.allow_flag:
            cap = min(remaining_s * 0.25, max(_MIN_THINK_S, remaining_s - 0.5))
            if remaining_s <= 0.6:
                cap = remaining_s * 0.25
            return max(_MIN_THINK_S, min(scaled, cap))
        return max(_MIN_THINK_S, scaled)


class StockfishOpponent:
    def __init__(
        self,
        engine_path: str | Path = "stockfish",
        *,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
        self._engine.configure({"Threads": threads, "Hash": hash_mb})
        self._active_rung: str | None = None

    def __enter__(self) -> StockfishOpponent:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._engine.quit()

    def _configure_rung(self, rung: GauntletRung) -> None:
        if self._active_rung == rung.name:
            return
        options: dict[str, int | bool] = {}
        if rung.uci_elo is not None:
            options["UCI_LimitStrength"] = True
            options["UCI_Elo"] = rung.uci_elo
        else:
            if "UCI_LimitStrength" in self._engine.options:
                options["UCI_LimitStrength"] = False
            options["Skill Level"] = int(rung.skill or 0)
        self._engine.configure(options)
        self._active_rung = rung.name

    def select_move(
        self,
        board: chess.Board,
        rung: GauntletRung,
        rng: np.random.Generator,
    ) -> chess.Move:
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("cannot select move from terminal board")
        if rung.random_prob > 0.0 and float(rng.random()) < rung.random_prob:
            return legal[int(rng.integers(0, len(legal)))]
        self._configure_rung(rung)
        result = self._engine.play(board, chess.engine.Limit(nodes=rung.nodes_per_move))
        if result.move is None:
            raise RuntimeError(f"engine returned no move for rung {rung.name}")
        return result.move


@dataclass(slots=True, frozen=True)
class GauntletGameResult:
    game_id: str
    rung: str
    rung_elo: float | None
    tc_name: str
    model_color: str
    model_score: float
    result: str
    termination: str
    plies: int
    model_clock_final: float
    opp_clock_final: float
    moves: tuple[str, ...]
    clocks_after: tuple[float, ...]
    think_times: tuple[float, ...]


@dataclass(slots=True, frozen=True)
class EloEstimate:
    elo: float
    ci_lo: float
    ci_hi: float
    se: float
    n_games: int
    total_score: float
    win_rate: float
    n_boot: int
    is_extreme: bool = False

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "elo": self.elo,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "se": self.se,
            "n_games": self.n_games,
            "total_score": self.total_score,
            "win_rate": self.win_rate,
            "n_boot": self.n_boot,
            "is_extreme": self.is_extreme,
        }


@dataclass(slots=True, frozen=True)
class ScaleTransfer:
    mode: str
    slope: float
    intercept: float
    wrss_offset: float
    wrss_affine: float
    f_stat: float | None
    p_value: float | None
    n_points: int

    def transform(self, elo: float) -> float:
        return self.slope * float(elo) + self.intercept

    def transform_estimate(self, est: EloEstimate) -> EloEstimate:
        t_lo = self.transform(est.ci_lo)
        t_hi = self.transform(est.ci_hi)
        return replace(
            est,
            elo=self.transform(est.elo),
            ci_lo=min(t_lo, t_hi),
            ci_hi=max(t_lo, t_hi),
            se=abs(self.slope) * est.se,
        )

    def to_dict(self) -> dict[str, str | int | float | None]:
        return {
            "mode": self.mode,
            "slope": self.slope,
            "intercept": self.intercept,
            "wrss_offset": self.wrss_offset,
            "wrss_affine": self.wrss_affine,
            "f_stat": self.f_stat,
            "p_value": self.p_value,
            "n_points": self.n_points,
        }


def _choose_policy_move(
    fen: str,
    move_probs: Mapping[str, float],
    *,
    sample_moves: bool,
    rng: np.random.Generator,
) -> chess.Move:
    probs = validate_move_probs(fen, move_probs)
    items = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    if not sample_moves:
        return chess.Move.from_uci(items[0][0])
    ucis = [m for m, _ in items]
    weights = np.array([p for _, p in items], dtype=np.float64)
    weights /= weights.sum()
    idx = int(rng.choice(len(ucis), p=weights))
    return chess.Move.from_uci(ucis[idx])


def _board_outcome_score(board: chess.Board, model_color: chess.Color) -> tuple[float, str, str]:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return 0.5, "1/2-1/2", "max_plies"
    result_str = outcome.result()
    term = outcome.termination.name.lower()
    if outcome.winner is None:
        return 0.5, result_str, term
    score = 1.0 if outcome.winner == model_color else 0.0
    return score, result_str, term


def play_gauntlet_game(
    policy: ModelPolicy,
    opponent: OpponentEngine,
    rung: GauntletRung,
    tc: TimeControl,
    *,
    model_color: chess.Color = chess.WHITE,
    model_elo: int = 1800,
    opp_clock_policy: OpponentClockPolicy | None = None,
    resign_threshold: float | None = None,
    sample_moves: bool = False,
    default_think_s: float = 2.0,
    max_plies: int = 400,
    seed: int = 0,
    game_id: str = "gauntlet_0",
    month: str = "2026-09",
    starting_fen: str | None = None,
) -> GauntletGameResult:
    rng = np.random.default_rng(seed)
    opp_clk_model = opp_clock_policy if opp_clock_policy is not None else HumanPaceClock()
    board = chess.Board() if starting_fen is None else chess.Board(starting_fen)
    model_clock = float(tc.base)
    opp_clock = float(tc.base)
    speed = speed_bucket(tc.base, tc.inc)
    opp_elo_int = int(round(rung.nominal_elo)) if rung.nominal_elo is not None else 1200

    moves: list[str] = []
    clocks_after: list[float] = []
    think_times: list[float] = []
    color_label = "white" if model_color == chess.WHITE else "black"

    while len(moves) < max_plies and not board.is_game_over(claim_draw=True):
        ply = len(moves)
        if board.turn == model_color:
            pos = EvalPosition(
                game_id=game_id,
                month=month,
                ply=ply,
                fen=board.fen(),
                moves_prefix=tuple(moves),
                clocks_prefix=tuple(clocks_after),
                think_prefix=tuple(think_times),
                target_move="",
                target_think_s=None,
                target_resign=False,
                mover_outcome=0,
                self_elo=model_elo,
                opp_elo=opp_elo_int,
                tc_base=tc.base,
                tc_inc=tc.inc,
                self_clock_before=model_clock,
                opp_clock_before=opp_clock,
                speed=speed,
                clock_band=clock_bucket(model_clock, tc.base),
                think_band=None,
                under_30s=model_clock < 30.0,
                phase=game_phase(board, ply),
                venue="gauntlet",
                is_verified_human=False,
            )
            pred = policy.predict(pos)
            if (
                resign_threshold is not None
                and pred.resign_prob is not None
                and pred.resign_prob >= resign_threshold
            ):
                res = "0-1" if model_color == chess.WHITE else "1-0"
                return GauntletGameResult(
                    game_id=game_id,
                    rung=rung.name,
                    rung_elo=rung.nominal_elo,
                    tc_name=tc.name,
                    model_color=color_label,
                    model_score=0.0,
                    result=res,
                    termination="resign",
                    plies=len(moves),
                    model_clock_final=model_clock,
                    opp_clock_final=opp_clock,
                    moves=tuple(moves),
                    clocks_after=tuple(clocks_after),
                    think_times=tuple(think_times),
                )

            raw_think = default_think_s if pred.think_s is None else float(pred.think_s)
            if not math.isfinite(raw_think):
                raise ValueError(f"non-finite think_s from policy: {pred.think_s!r}")
            think_s = max(_MIN_THINK_S, raw_think)
            remaining = model_clock - think_s
            if remaining <= 0.0:
                if board.has_insufficient_material(not model_color):
                    score, res, term = 0.5, "1/2-1/2", "time_insufficient"
                else:
                    res = "0-1" if model_color == chess.WHITE else "1-0"
                    score, term = 0.0, "time_forfeit"
                return GauntletGameResult(
                    game_id=game_id,
                    rung=rung.name,
                    rung_elo=rung.nominal_elo,
                    tc_name=tc.name,
                    model_color=color_label,
                    model_score=score,
                    result=res,
                    termination=term,
                    plies=len(moves),
                    model_clock_final=0.0,
                    opp_clock_final=opp_clock,
                    moves=tuple(moves),
                    clocks_after=tuple(clocks_after),
                    think_times=tuple(think_times),
                )

            move = _choose_policy_move(
                board.fen(),
                pred.move_probs,
                sample_moves=sample_moves,
                rng=rng,
            )
            model_clock = remaining + float(tc.inc)
            board.push(move)
            moves.append(move.uci())
            clocks_after.append(model_clock)
            think_times.append(think_s)
        else:
            opp_think = max(
                _MIN_THINK_S,
                float(opp_clk_model.think_time(board, opp_clock, tc, ply, rng)),
            )
            opp_rem = opp_clock - opp_think
            if opp_rem <= 0.0:
                if board.has_insufficient_material(model_color):
                    score, res, term = 0.5, "1/2-1/2", "time_insufficient"
                else:
                    res = "1-0" if model_color == chess.WHITE else "0-1"
                    score, term = 1.0, "time_forfeit"
                return GauntletGameResult(
                    game_id=game_id,
                    rung=rung.name,
                    rung_elo=rung.nominal_elo,
                    tc_name=tc.name,
                    model_color=color_label,
                    model_score=score,
                    result=res,
                    termination=term,
                    plies=len(moves),
                    model_clock_final=model_clock,
                    opp_clock_final=0.0,
                    moves=tuple(moves),
                    clocks_after=tuple(clocks_after),
                    think_times=tuple(think_times),
                )

            move = opponent.select_move(board, rung, rng)
            if move not in board.legal_moves:
                raise ValueError(f"opponent returned illegal move {move.uci()!r}")
            opp_clock = opp_rem + float(tc.inc)
            board.push(move)
            moves.append(move.uci())
            clocks_after.append(opp_clock)
            think_times.append(opp_think)

    score, res, term = _board_outcome_score(board, model_color)
    return GauntletGameResult(
        game_id=game_id,
        rung=rung.name,
        rung_elo=rung.nominal_elo,
        tc_name=tc.name,
        model_color=color_label,
        model_score=score,
        result=res,
        termination=term,
        plies=len(moves),
        model_clock_final=model_clock,
        opp_clock_final=opp_clock,
        moves=tuple(moves),
        clocks_after=tuple(clocks_after),
        think_times=tuple(think_times),
    )


def run_gauntlet(
    policy: ModelPolicy,
    opponent: OpponentEngine,
    rungs: Sequence[GauntletRung],
    tc: TimeControl,
    *,
    games_per_rung: int = 2,
    model_elo: int = 1800,
    opp_clock_policy: OpponentClockPolicy | None = None,
    resign_threshold: float | None = None,
    sample_moves: bool = False,
    default_think_s: float = 2.0,
    max_plies: int = 400,
    seed: int = 0,
) -> list[GauntletGameResult]:
    if games_per_rung < 1:
        raise ValueError(f"games_per_rung must be >= 1, got {games_per_rung}")
    results: list[GauntletGameResult] = []
    game_idx = 0
    for rung in rungs:
        for k in range(games_per_rung):
            color = chess.WHITE if (k % 2 == 0) else chess.BLACK
            gid = f"{tc.name}_{rung.name}_{k}"
            results.append(
                play_gauntlet_game(
                    policy,
                    opponent,
                    rung,
                    tc,
                    model_color=color,
                    model_elo=model_elo,
                    opp_clock_policy=opp_clock_policy,
                    resign_threshold=resign_threshold,
                    sample_moves=sample_moves,
                    default_think_s=default_think_s,
                    max_plies=max_plies,
                    seed=seed + game_idx,
                    game_id=gid,
                )
            )
            game_idx += 1
    return results


def _elo_expected(theta: float | np.ndarray, opp_elos: np.ndarray) -> np.ndarray:
    z = np.clip(_ELO_LOG_SCALE * (opp_elos - theta), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(z))


def _solve_elo_mle_scalar(
    opp_elos: np.ndarray,
    scores: np.ndarray,
    *,
    pseudo_draw: float = 0.25,
) -> tuple[float, bool]:
    total_score = float(scores.sum())
    n = float(scores.size)
    is_extreme = total_score <= 0.0 or total_score >= n
    if is_extreme:
        # Add a tiny symmetric draw at mean opponent rating so degenerate 0%/100% samples stay finite.
        mean_r = float(np.mean(opp_elos))
        opp_elos = np.append(opp_elos, mean_r)
        scores = np.append(scores, 0.5)
        weights = np.ones(opp_elos.size, dtype=np.float64)
        weights[-1] = 2.0 * pseudo_draw
        target = float(np.dot(weights, scores))

        def resid(theta: float) -> float:
            return float(np.dot(weights, _elo_expected(theta, opp_elos))) - target
    else:
        target = total_score

        def resid(theta: float) -> float:
            return float(_elo_expected(theta, opp_elos).sum()) - target

    lo = float(opp_elos.min()) - 800.0
    hi = float(opp_elos.max()) + 800.0
    while resid(lo) > 0.0:
        lo -= 800.0
    while resid(hi) < 0.0:
        hi += 800.0
    return float(brentq(resid, lo, hi, xtol=1e-9, rtol=1e-12)), is_extreme


def _solve_elo_mle_batch(
    opp_elos: np.ndarray,
    scores: np.ndarray,
    *,
    pseudo_draw: float = 0.25,
) -> np.ndarray:
    # opp_elos, scores have shape (B, N).
    b_size, n = opp_elos.shape
    totals = scores.sum(axis=1)
    extreme = (totals <= 0.0) | (totals >= float(n))
    mean_r = opp_elos.mean(axis=1)
    theta = mean_r.copy()
    pw = np.where(extreme, 2.0 * pseudo_draw, 0.0)
    target = totals + 0.5 * pw

    for _ in range(30):
        p = _elo_expected(theta[:, None], opp_elos)
        p_pseudo = _elo_expected(theta, mean_r)
        grad = target - (p.sum(axis=1) + pw * p_pseudo)
        hess = _ELO_LOG_SCALE * ((p * (1.0 - p)).sum(axis=1) + pw * p_pseudo * (1.0 - p_pseudo))
        step = np.clip(grad / np.maximum(hess, 1e-12), -400.0, 400.0)
        theta += step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return theta


def estimate_elo(
    games: Sequence[GauntletGameResult] | Sequence[tuple[float, float]],
    *,
    rung_elos: Mapping[str, float] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> EloEstimate:
    if not games:
        raise ValueError("games must not be empty")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    opp_list: list[float] = []
    score_list: list[float] = []
    for entry in games:
        if isinstance(entry, GauntletGameResult):
            r_elo = (
                rung_elos[entry.rung]
                if (rung_elos is not None and entry.rung in rung_elos)
                else entry.rung_elo
            )
            if r_elo is None:
                raise ValueError(
                    f"no Elo rating available for rung {entry.rung!r}; pass rung_elos"
                )
            opp_list.append(float(r_elo))
            score_list.append(float(entry.model_score))
        else:
            r_elo, sc = entry
            opp_list.append(float(r_elo))
            score_list.append(float(sc))

    opp_elos = np.asarray(opp_list, dtype=np.float64)
    scores = np.asarray(score_list, dtype=np.float64)
    if np.any((scores < 0.0) | (scores > 1.0) | ~np.isfinite(scores)):
        raise ValueError("game scores must be finite values in [0, 1]")
    if np.any(~np.isfinite(opp_elos)):
        raise ValueError("opponent Elos must be finite")

    hat, is_extreme = _solve_elo_mle_scalar(opp_elos, scores)
    p_hat = _elo_expected(hat, opp_elos)
    fisher = (_ELO_LOG_SCALE ** 2) * float(np.sum(p_hat * (1.0 - p_hat)))
    se = float(1.0 / math.sqrt(fisher)) if fisher > 1e-12 else float("inf")

    n = scores.size
    if n == 1:
        ci_lo = hat
        ci_hi = hat
    else:
        rng = np.random.default_rng(seed)
        chunk = max(1, min(n_boot, 2_000_000 // n))
        boot_elos = np.empty(n_boot, dtype=np.float64)
        offset = 0
        while offset < n_boot:
            step = min(chunk, n_boot - offset)
            idx = rng.integers(0, n, size=(step, n))
            boot_elos[offset : offset + step] = _solve_elo_mle_batch(
                opp_elos[idx], scores[idx]
            )
            offset += step
        lo_q, hi_q = np.quantile(boot_elos, [alpha / 2.0, 1.0 - alpha / 2.0])
        ci_lo = float(lo_q)
        ci_hi = float(hi_q)

    total_score = float(scores.sum())
    return EloEstimate(
        elo=hat,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        se=se,
        n_games=n,
        total_score=total_score,
        win_rate=total_score / n,
        n_boot=n_boot,
        is_extreme=is_extreme,
    )


def fit_scale_transfer(
    source_elos: Sequence[float],
    target_elos: Sequence[float],
    *,
    ses: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    mode: str = "auto",
    alpha: float = 0.05,
) -> ScaleTransfer:
    if mode not in {"auto", "offset", "affine"}:
        raise ValueError(f"mode must be 'auto', 'offset', or 'affine', got {mode!r}")
    if ses is not None and weights is not None:
        raise ValueError("specify at most one of ses or weights")

    x = np.asarray(source_elos, dtype=np.float64)
    y = np.asarray(target_elos, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size == 0:
        raise ValueError("source_elos and target_elos must be non-empty 1D sequences of equal length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("source_elos and target_elos must be finite")

    if ses is not None:
        se_arr = np.asarray(ses, dtype=np.float64)
        if se_arr.shape != x.shape or np.any(se_arr <= 0.0) or not np.all(np.isfinite(se_arr)):
            raise ValueError("ses must be positive finite values matching source_elos length")
        w = 1.0 / (se_arr ** 2)
    elif weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != x.shape or np.any(w <= 0.0) or not np.all(np.isfinite(w)):
            raise ValueError("weights must be positive finite values matching source_elos length")
    else:
        w = np.ones_like(x)

    n = int(x.size)
    w_sum = float(w.sum())

    # 1-parameter offset model: y = x + b0.
    offset_b0 = float(np.sum(w * (y - x)) / w_sum)
    wrss_offset = float(np.sum(w * ((y - (x + offset_b0)) ** 2)))

    # 2-parameter affine model: y = b1 * x + b0.
    x_bar = float(np.sum(w * x) / w_sum)
    y_bar = float(np.sum(w * y) / w_sum)
    dx = x - x_bar
    sxx = float(np.sum(w * dx * dx))

    if sxx <= 1e-12:
        if mode == "affine":
            raise ValueError("cannot fit affine transfer when source_elos have zero variance")
        return ScaleTransfer(
            mode="offset",
            slope=1.0,
            intercept=offset_b0,
            wrss_offset=wrss_offset,
            wrss_affine=wrss_offset,
            f_stat=None,
            p_value=None,
            n_points=n,
        )

    affine_b1 = float(np.sum(w * dx * (y - y_bar)) / sxx)
    affine_b0 = y_bar - affine_b1 * x_bar
    wrss_affine = float(np.sum(w * ((y - (affine_b1 * x + affine_b0)) ** 2)))

    f_stat: float | None = None
    p_value: float | None = None
    if n >= 3:
        df2 = n - 2
        gain = max(0.0, wrss_offset - wrss_affine)
        if wrss_affine <= 1e-12:
            if gain > 1e-12:
                f_stat = float("inf")
                p_value = 0.0
            else:
                f_stat = 0.0
                p_value = 1.0
        else:
            f_stat = float(gain / (wrss_affine / df2))
            p_value = float(f_dist.sf(f_stat, 1, df2))

    if mode == "offset":
        chosen = "offset"
    elif mode == "affine":
        chosen = "affine"
    else:
        chosen = "affine" if (n >= 3 and p_value is not None and p_value < alpha) else "offset"

    if chosen == "offset":
        return ScaleTransfer(
            mode="offset",
            slope=1.0,
            intercept=offset_b0,
            wrss_offset=wrss_offset,
            wrss_affine=wrss_affine,
            f_stat=f_stat,
            p_value=p_value,
            n_points=n,
        )
    return ScaleTransfer(
        mode="affine",
        slope=affine_b1,
        intercept=affine_b0,
        wrss_offset=wrss_offset,
        wrss_affine=wrss_affine,
        f_stat=f_stat,
        p_value=p_value,
        n_points=n,
    )
