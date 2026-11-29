from __future__ import annotations

import math
from pathlib import Path

import chess
import numpy as np
import pytest

from ponder.eval import (
    DEFAULT_RUNGS,
    MOVE_CLASSES,
    CandidateEval,
    FixedFractionClock,
    GauntletRung,
    HumanPaceClock,
    TimeControl,
    class_l1_error,
    classify_blunder,
    classify_candidates,
    classify_move,
    clip_cp,
    compute_cpl,
    cp_to_win_prob,
    diagnose_blunder,
    elo_bin,
    estimate_elo,
    expected_class_distribution,
    expected_cpls_by_class,
    fit_scale_transfer,
    inject_clock,
    load_gauntlet_config,
    mhpd_error,
    paired_cluster_ci,
    permute_clocks,
    play_gauntlet_game,
    roc_auc_exact,
    run_gauntlet,
    score_position,
    score_positions,
    severity_mae,
    stratified_summary,
    summarize_scores,
    validate_move_probs,
)
from ponder.schema import EvalPosition, GameRecord, Prediction, extract_position

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "phase1_eval.json"


def _make_game(
    game_id: str,
    *,
    white_elo: int = 1650,
    black_elo: int = 1620,
    tc_base: int = 600,
    tc_inc: int = 0,
    result: str = "1-0",
    moves: tuple[str, ...] = ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"),
    clocks_after: tuple[float, ...] = (600.0, 600.0, 596.0, 594.0, 585.0, 22.0),
) -> GameRecord:
    return GameRecord(
        game_id=game_id,
        month="2026-09",
        white="w_player",
        black="b_player",
        white_elo=white_elo,
        black_elo=black_elo,
        tc_base=tc_base,
        tc_inc=tc_inc,
        result=result,
        termination="normal",
        moves=moves,
        clocks_after=clocks_after,
    )


def _uniform_move_probs(fen: str) -> dict[str, float]:
    legal = [mv.uci() for mv in chess.Board(fen).legal_moves]
    p = 1.0 / len(legal)
    return {mv: p for mv in legal}


def test_validate_move_probs_strict_checks_and_renormalization() -> None:
    fen = chess.STARTING_FEN
    norm = validate_move_probs(fen, {"e2e4": 0.6004, "d2d4": 0.4000})
    assert math.isclose(sum(norm.values()), 1.0, abs_tol=1e-12)
    assert math.isclose(norm["e2e4"], 0.6004 / 1.0004, abs_tol=1e-12)

    with pytest.raises(ValueError):
        validate_move_probs(fen, {"e2e5": 1.0})
    with pytest.raises(ValueError):
        validate_move_probs(fen, {"e2e4": 0.99})
    with pytest.raises(ValueError):
        validate_move_probs(fen, {"e2e4": -0.1, "d2d4": 1.1})
    with pytest.raises(ValueError):
        validate_move_probs(fen, {"e2e4": float("nan")})
    with pytest.raises(ValueError):
        validate_move_probs(fen, {})


def test_metrics_perfect_and_uniform_analytical_identities() -> None:
    g_win = _make_game("g1", result="1-0")
    g_loss = _make_game("g2", result="0-1")
    g_draw = _make_game("g3", result="1/2-1/2")
    positions = [
        extract_position(g_win, ply=2),
        extract_position(g_loss, ply=4),
        extract_position(g_draw, ply=3),
    ]

    perfect_preds = [
        Prediction(
            move_probs={pos.target_move: 1.0},
            wdl=(
                (1.0, 0.0, 0.0)
                if pos.mover_outcome == 1
                else ((0.0, 1.0, 0.0) if pos.mover_outcome == 0 else (0.0, 0.0, 1.0))
            ),
            think_s=pos.target_think_s,
            resign_prob=1.0 if pos.target_resign else 0.0,
        )
        for pos in positions
    ]
    perfect_scores = score_positions(positions, perfect_preds)
    perfect_summary = summarize_scores(perfect_scores)
    assert perfect_summary.top1 == 1.0
    assert perfect_summary.top3 == 1.0
    assert perfect_summary.top5 == 1.0
    assert perfect_summary.nll == 0.0
    assert perfect_summary.wdl_brier == 0.0
    assert perfect_summary.wdl_logloss == 0.0
    assert perfect_summary.wdl_acc == 1.0
    assert perfect_summary.wdl_auc == 1.0
    assert perfect_summary.think_mae == 0.0
    assert perfect_summary.think_median_ae == 0.0
    assert math.isclose(perfect_summary.think_pearson_r or 0.0, 1.0, abs_tol=1e-12)
    assert math.isclose(perfect_summary.think_spearman_rho or 0.0, 1.0, abs_tol=1e-12)

    uniform_preds = [Prediction(move_probs=_uniform_move_probs(pos.fen)) for pos in positions]
    uniform_scores = score_positions(positions, uniform_preds)
    for pos, sc in zip(positions, uniform_scores, strict=True):
        k = chess.Board(pos.fen).legal_moves.count()
        assert sc.nll is not None
        assert math.isclose(sc.nll, math.log(k), rel_tol=1e-12, abs_tol=1e-12)


def test_roc_auc_exact_and_resign_f1() -> None:
    assert roc_auc_exact([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert roc_auc_exact([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert roc_auc_exact([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # 2 positives (scores 0.7, 0.4) vs 2 negatives (scores 0.4, 0.1):
    # pairs: (0.7>0.4: 1), (0.7>0.1: 1), (0.4==0.4: 0.5), (0.4>0.1: 1) => 3.5 / 4 = 0.875.
    assert math.isclose(roc_auc_exact([1, 1, 0, 0], [0.7, 0.4, 0.4, 0.1]) or 0.0, 0.875)
    assert roc_auc_exact([1, 1], [0.9, 0.2]) is None

    game = _make_game("resign_g", result="0-1")
    pos_move = extract_position(game, ply=4)
    pos_term = extract_position(game, ply=len(game.moves), terminal_resign=True)
    scores = score_positions(
        [pos_move, pos_term],
        [
            Prediction(move_probs={pos_move.target_move: 1.0}, resign_prob=0.1),
            Prediction(move_probs={}, resign_prob=0.9),
        ],
    )
    summary = summarize_scores(scores)
    assert summary.n_move_positions == 1
    assert summary.resign_precision == 1.0
    assert summary.resign_recall == 1.0
    assert summary.resign_f1 == 1.0


def test_stratified_summary_covers_all_axes_and_elo_bins() -> None:
    g_blitz = _make_game(
        "blitz1",
        white_elo=1450,
        black_elo=1420,
        tc_base=180,
        tc_inc=2,
        clocks_after=(180.0, 180.0, 179.0, 176.0, 173.0, 18.0),
    )
    g_rapid = _make_game(
        "rapid1",
        white_elo=2150,
        black_elo=2100,
        tc_base=600,
        tc_inc=0,
        clocks_after=(600.0, 600.0, 598.0, 595.0, 588.0, 20.0),
    )
    positions = [
        extract_position(g_blitz, ply=4),
        extract_position(g_rapid, ply=5),
    ]
    preds = [Prediction(move_probs={p.target_move: 1.0}) for p in positions]
    strata = stratified_summary(positions, preds)

    assert set(strata.keys()) == {
        "speed",
        "coarse_speed",
        "clock_band",
        "think_band",
        "under_30s",
        "phase",
        "elo_bin",
    }
    assert set(strata["speed"].keys()) == {"blitz", "rapid_10_0"}
    assert set(strata["coarse_speed"].keys()) == {"blitz", "rapid"}
    assert elo_bin(1450) == "1400_1600"
    assert elo_bin(2100) == "2000_2200"
    assert set(strata["elo_bin"].keys()) == {"1400_1600", "2000_2200"}
    assert strata["elo_bin"]["1400_1600"].top1 == 1.0


def test_paired_cluster_ci_constant_delta_and_cluster_invariance() -> None:
    # Constant delta across 20 games yields zero CI width.
    base_positions = [extract_position(_make_game(f"g{i}"), ply=2) for i in range(20)]
    preds_a = [Prediction(move_probs={p.target_move: 1.0}) for p in base_positions]
    preds_b = [Prediction(move_probs=_uniform_move_probs(p.fen)) for p in base_positions]
    scores_a = score_positions(base_positions, preds_a)
    scores_b = score_positions(base_positions, preds_b)

    ci_const = paired_cluster_ci(scores_a, scores_b, metric="nll", n_boot=1000, seed=42)
    expected_delta = -math.log(chess.Board(base_positions[0].fen).legal_moves.count())
    assert math.isclose(ci_const.mean, expected_delta, abs_tol=1e-12)
    assert math.isclose(ci_const.lo, expected_delta, abs_tol=1e-12)
    assert math.isclose(ci_const.hi, expected_delta, abs_tol=1e-12)

    # Heterogeneous per-game deltas: repeating every position 10x inside the same game_id
    # must leave cluster bootstrap CI identical (same seed, same clusters).
    rng = np.random.default_rng(7)
    single_a = []
    single_b = []
    rep_a = []
    rep_b = []
    for g_idx in range(30):
        pos = extract_position(_make_game(f"cluster_{g_idx}"), ply=2)
        p_a = float(rng.uniform(0.2, 0.9))
        p_b = float(rng.uniform(0.2, 0.9))
        other = next(m.uci() for m in chess.Board(pos.fen).legal_moves if m.uci() != pos.target_move)
        sa = score_position(pos, Prediction(move_probs={pos.target_move: p_a, other: 1.0 - p_a}))
        sb = score_position(pos, Prediction(move_probs={pos.target_move: p_b, other: 1.0 - p_b}))
        single_a.append(sa)
        single_b.append(sb)
        for k in range(10):
            rep_a.append(sa)
            rep_b.append(sb)

    ci_single = paired_cluster_ci(single_a, single_b, metric="nll", n_boot=1500, seed=123)
    ci_rep = paired_cluster_ci(rep_a, rep_b, metric="nll", n_boot=1500, seed=123)
    assert ci_single.n_clusters == ci_rep.n_clusters == 30
    assert math.isclose(ci_single.mean, ci_rep.mean, abs_tol=1e-12)
    assert math.isclose(ci_single.lo, ci_rep.lo, abs_tol=1e-12)
    assert math.isclose(ci_single.hi, ci_rep.hi, abs_tol=1e-12)
    assert ci_single.hi > ci_single.lo


def test_forensics_mhpd_error_calibrated_and_miscalibrated() -> None:
    # Construct 100 positions where human targets follow the exact model distribution:
    # e2e4 (0.50), d2d4 (0.35), g1f3 (0.15). At alpha=0.80, HPD shell is {e2e4, d2d4} with mass 0.85.
    dist = {"e2e4": 0.50, "d2d4": 0.35, "g1f3": 0.15}
    targets = ["e2e4"] * 50 + ["d2d4"] * 35 + ["g1f3"] * 15
    positions = [
        extract_position(
            _make_game(f"cal_{i}", moves=(mv, "e7e5"), clocks_after=(600.0, 600.0)),
            ply=0,
        )
        for i, mv in enumerate(targets)
    ]
    preds = [Prediction(move_probs=dist) for _ in positions]
    res = mhpd_error(positions, preds, alpha=0.80)
    assert math.isclose(res.expected_coverage, 0.85, abs_tol=1e-12)
    assert math.isclose(res.empirical_coverage, 0.85, abs_tol=1e-12)
    assert math.isclose(res.signed_error_pp, 0.0, abs_tol=1e-12)
    assert math.isclose(res.abs_error_pp, 0.0, abs_tol=1e-12)
    assert math.isclose(res.mean_shell_size, 2.0, abs_tol=1e-12)

    # Overconfident predictor puts 0.90 on e2e4 (shell={e2e4}, expected 0.90) while humans play it 0.50.
    over_preds = [Prediction(move_probs={"e2e4": 0.90, "d2d4": 0.05, "g1f3": 0.05}) for _ in positions]
    res_over = mhpd_error(positions, over_preds, alpha=0.80)
    assert math.isclose(res_over.signed_error_pp, -40.0, abs_tol=1e-12)
    assert math.isclose(res_over.abs_error_pp, 40.0, abs_tol=1e-12)


def test_forensics_move_classes_l1_and_severity_mae() -> None:
    assert math.isclose(cp_to_win_prob(0.0), 0.5, abs_tol=1e-12)
    assert math.isclose(cp_to_win_prob(250.0) + cp_to_win_prob(-250.0), 1.0, abs_tol=1e-12)
    assert clip_cp(None, 3) == 1000.0
    assert clip_cp(None, -2) == -1000.0
    assert clip_cp(1500, None) == 1000.0

    cands = [
        CandidateEval("e2e4", cp=100, mate=None, wdl_expected=0.60),
        CandidateEval("d2d4", cp=85, mate=None, wdl_expected=0.585),
        CandidateEval("c2c4", cp=50, mate=None, wdl_expected=0.56),
        CandidateEval("g1f3", cp=0, mate=None, wdl_expected=0.52),
        CandidateEval("b1c3", cp=-80, mate=None, wdl_expected=0.45),
        CandidateEval("f2f3", cp=-350, mate=None, wdl_expected=0.25),
    ]
    ann = classify_candidates(cands)
    assert [ann[c.move_uci].move_class for c in cands] == list(MOVE_CLASSES)
    assert compute_cpl(cands[0], cands[-1]) == 450.0
    assert classify_move(0.60, 0.30) == "blunder"

    move_classes = {u: a.move_class for u, a in ann.items()}
    move_cpls = {u: a.cpl for u, a in ann.items()}
    probs = {"e2e4": 0.40, "d2d4": 0.20, "c2c4": 0.15, "g1f3": 0.10, "b1c3": 0.10, "f2f3": 0.05}
    exp_dist = expected_class_distribution(probs, move_classes)
    assert math.isclose(class_l1_error(exp_dist, exp_dist), 0.0, abs_tol=1e-12)

    human_labels = ["best"] * 40 + ["excellent"] * 20 + ["good"] * 15 + ["inaccuracy"] * 10 + ["mistake"] * 10 + ["blunder"] * 5
    assert math.isclose(class_l1_error(human_labels, exp_dist), 0.0, abs_tol=1e-12)
    assert math.isclose(class_l1_error(["best"], {"blunder": 1.0}), 200.0, abs_tol=1e-12)

    model_cpls = expected_cpls_by_class([probs], [move_classes], [move_cpls])
    human_cpls = {
        "best": [0.0, 0.0],
        "inaccuracy": [110.0, 90.0],
        "blunder": [500.0, 400.0],
    }
    # Expected diffs: |0 - 0| = 0, |100 - 100| = 0, |450 - 450| = 0.
    assert math.isclose(severity_mae(human_cpls, model_cpls), 0.0, abs_tol=1e-12)
    shifted = {"best": 10.0, "blunder": 500.0}
    # |10 - 0| = 10, |500 - 450| = 50 -> mean = 30.0.
    assert math.isclose(severity_mae(shifted, model_cpls), 30.0, abs_tol=1e-12)


def test_forensics_blunder_types() -> None:
    # 1. Higher-value piece drop: White moves Queen onto f6 where Black Knight on d7 captures it (even though pawn on g5 defends f6).
    board_high = chess.Board("4k3/3n4/8/6P1/8/8/8/4KQ2 w - - 0 1")
    reply_high = CandidateEval("d7f6", cp=800, mate=None, wdl_expected=0.95, pv=("d7f6", "g5f6"))
    assert classify_blunder(board_high, "f1f6", reply_high) == "piece_drop"

    # 2. Undefended piece drop: White moves Knight to c5 where Black Queen on c8 captures it with no legal recapture.
    board_undef = chess.Board("2q1k3/8/8/8/8/3N4/8/4K3 w - - 0 1")
    reply_undef = CandidateEval("c8c5", cp=350, mate=None, wdl_expected=0.80, pv=("c8c5",))
    assert classify_blunder(board_undef, "d3c5", reply_undef) == "piece_drop"

    # 3. Tactical oversight: non-capture mating reply (Fool's mate setup, White plays g2g4 allowing d8h4#).
    board_tact = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2")

    class _MockEval:
        def evaluate(self, board: chess.Board, *, nodes: int, multipv: int = 1) -> list[CandidateEval]:
            del board, nodes, multipv
            return [CandidateEval("d8h4", cp=None, mate=1, wdl_expected=1.0, pv=("d8h4",))]

    assert diagnose_blunder(board_tact, "g2g4", _MockEval(), nodes=1000) == "tactical_oversight"


def test_counterfactual_clock_inject_and_permute() -> None:
    g1 = _make_game("r1", tc_base=600, tc_inc=0, clocks_after=(600.0, 600.0, 580.0, 570.0, 540.0, 520.0))
    g2 = _make_game("r2", tc_base=600, tc_inc=0, clocks_after=(600.0, 600.0, 400.0, 410.0, 120.0, 90.0))
    g3 = _make_game("r3", tc_base=600, tc_inc=0, clocks_after=(600.0, 600.0, 300.0, 290.0, 25.0, 15.0))
    g_blitz = _make_game("b1", tc_base=180, tc_inc=2, clocks_after=(180.0, 180.0, 175.0, 170.0, 150.0, 140.0))

    positions = [
        extract_position(g1, ply=4),
        extract_position(g2, ply=4),
        extract_position(g3, ply=4),
        extract_position(g_blitz, ply=4),
    ]

    injected = inject_clock(positions, frac=0.04)
    for orig, mod in zip(positions, injected, strict=True):
        mod.validate()
        assert mod.fen == orig.fen
        assert mod.moves_prefix == orig.moves_prefix
        assert mod.target_move == orig.target_move
        assert mod.self_clock_before == pytest.approx(orig.tc_base * 0.04)
        assert mod.opp_clock_before == pytest.approx(orig.tc_base * 0.04)
        assert mod.clock_band == "critical"
        assert mod.under_30s is True

    permuted = permute_clocks(positions, seed=11)
    for orig, mod in zip(positions, permuted, strict=True):
        mod.validate()
        assert mod.fen == orig.fen
        assert mod.moves_prefix == orig.moves_prefix
        assert mod.target_move == orig.target_move
        assert mod.speed == orig.speed
    # Singleton blitz bucket must stay unchanged; rapid_10_0 bucket of 3 must derange all clocks.
    assert permuted[3].self_clock_before == positions[3].self_clock_before
    for i in range(3):
        assert permuted[i].self_clock_before != positions[i].self_clock_before
    assert sorted(p.self_clock_before for p in permuted[:3]) == sorted(
        p.self_clock_before for p in positions[:3]
    )


def test_gauntlet_config_matches_14_rungs() -> None:
    rungs, tcs, nodes = load_gauntlet_config(CONFIG_PATH)
    assert nodes == 30000
    assert len(rungs) == 14
    assert [r.name for r in rungs] == [r.name for r in DEFAULT_RUNGS]
    assert len(tcs) == 3
    assert [tc.name for tc in tcs] == ["blitz_3_2", "rapid_10_0", "rapid_15_10"]


def test_gauntlet_elo_mle_and_scale_transfer() -> None:
    true_elo = 1950.0
    opp_grid = [1320.0, 1500.0, 1700.0, 1900.0, 2100.0, 2300.0, 2500.0]

    # Exact fractional logistic expectations recover true Elo to machine precision.
    exact_pairs = [
        (r, 1.0 / (1.0 + 10.0 ** ((r - true_elo) / 400.0)))
        for r in opp_grid
        for _ in range(10)
    ]
    exact_est = estimate_elo(exact_pairs, n_boot=200, seed=0)
    assert math.isclose(exact_est.elo, true_elo, abs_tol=1e-6)
    assert not exact_est.is_extreme

    # Stochastic Bernoulli simulation recovers true Elo within < 5 Elo with large sample.
    rng = np.random.default_rng(2026)
    sim_pairs: list[tuple[float, float]] = []
    for r in opp_grid:
        p = 1.0 / (1.0 + 10.0 ** ((r - true_elo) / 400.0))
        draws = rng.binomial(1, p, size=400)
        sim_pairs.extend((r, float(d)) for d in draws)
    sim_est = estimate_elo(sim_pairs, n_boot=500, seed=9)
    assert abs(sim_est.elo - true_elo) < 5.0
    assert sim_est.ci_lo <= true_elo <= sim_est.ci_hi

    # Extreme 100% score stays finite.
    extreme_est = estimate_elo([(1500.0, 1.0)] * 10, n_boot=200, seed=1)
    assert extreme_est.is_extreme
    assert math.isfinite(extreme_est.elo)
    assert math.isfinite(extreme_est.ci_lo) and math.isfinite(extreme_est.ci_hi)

    # Scale transfer: pure offset selects "offset", true affine selects "affine".
    src = [1400.0, 1600.0, 1800.0, 2000.0, 2200.0]
    ses = [15.0, 12.0, 10.0, 12.0, 18.0]
    offset_tgt = [x + 175.0 + d for x, d in zip(src, [2.0, -3.0, 1.0, 2.5, -2.0], strict=True)]
    tr_off = fit_scale_transfer(src, offset_tgt, ses=ses)
    assert tr_off.mode == "offset"
    assert tr_off.slope == 1.0
    assert abs(tr_off.intercept - 175.0) < 3.0

    affine_tgt = [1.25 * x - 300.0 + d for x, d in zip(src, [1.5, -1.0, 0.5, -1.5, 1.0], strict=True)]
    tr_aff = fit_scale_transfer(src, affine_tgt, ses=ses)
    assert tr_aff.mode == "affine"
    assert abs(tr_aff.slope - 1.25) < 0.01
    assert abs(tr_aff.intercept - (-300.0)) < 15.0
    mapped = tr_aff.transform_estimate(sim_est)
    assert math.isclose(mapped.elo, tr_aff.transform(sim_est.elo), abs_tol=1e-9)
    assert mapped.ci_lo < mapped.elo < mapped.ci_hi


def test_gauntlet_virtual_clock_increment_flagging_and_resign() -> None:
    class _FirstLegalOpponent:
        def select_move(
            self,
            board: chess.Board,
            rung: GauntletRung,
            rng: np.random.Generator,
        ) -> chess.Move:
            del rung, rng
            return sorted(board.legal_moves, key=lambda m: m.uci())[0]

    class _ConstantThinkPolicy:
        def __init__(self, think_s: float, resign_prob: float = 0.0) -> None:
            self.think_s = think_s
            self.resign_prob = resign_prob
            self.seen_opp_clocks: list[float] = []
            self.seen_self_clocks: list[float] = []

        def predict(self, pos: EvalPosition) -> Prediction:
            if pos.opp_clock_before is not None:
                self.seen_opp_clocks.append(pos.opp_clock_before)
            if pos.self_clock_before is not None:
                self.seen_self_clocks.append(pos.self_clock_before)
            first = sorted(chess.Board(pos.fen).legal_moves, key=lambda m: m.uci())[0].uci()
            return Prediction(
                move_probs={first: 1.0},
                think_s=self.think_s,
                resign_prob=self.resign_prob,
            )

    rung = GauntletRung(name="elo_1500", uci_elo=1500)
    opp = _FirstLegalOpponent()

    # 1. Clock increment + clamped minimum think_s >= 0.1 + realistic opp clock tracking.
    tc_inc = TimeControl(name="blitz_60_2", base=60, inc=2)
    fast_policy = _ConstantThinkPolicy(think_s=0.01)
    res_inc = play_gauntlet_game(
        fast_policy,
        opp,
        rung,
        tc_inc,
        model_color=chess.WHITE,
        opp_clock_policy=FixedFractionClock(fraction=0.05, min_s=1.0, max_s=5.0),
        max_plies=6,
        seed=0,
    )
    assert res_inc.plies == 6
    # White's 3 moves each spend clamped 0.1s and gain 2.0s => +1.9s per move: 60 -> 61.9 -> 63.8 -> 65.7.
    assert math.isclose(res_inc.model_clock_final, 65.7, abs_tol=1e-9)
    assert fast_policy.seen_self_clocks == pytest.approx([60.0, 61.9, 63.8])
    # Opponent spends fraction 0.05 (3.0s) and gains 2.0s => 60 -> 59.0 -> 58.05 on subsequent model turns.
    assert fast_policy.seen_opp_clocks[0] == 60.0
    assert fast_policy.seen_opp_clocks[1] < 60.0
    assert fast_policy.seen_opp_clocks[2] < fast_policy.seen_opp_clocks[1]

    # 2. Flagging on time loses when opponent has mating material.
    tc_short = TimeControl(name="bullet_10_0", base=10, inc=0)
    slow_policy = _ConstantThinkPolicy(think_s=6.0)
    res_flag = play_gauntlet_game(
        slow_policy,
        opp,
        rung,
        tc_short,
        model_color=chess.WHITE,
        opp_clock_policy=HumanPaceClock(jitter_std=0.0),
        max_plies=20,
        seed=0,
    )
    # Move 1 leaves 4.0s; move 2 spends 6.0s -> <= 0.0s -> flag.
    assert res_flag.termination == "time_forfeit"
    assert res_flag.model_score == 0.0
    assert res_flag.result == "0-1"
    assert res_flag.model_clock_final == 0.0

    # 3. Flagging when opponent has insufficient mating material is a draw.
    res_insuff = play_gauntlet_game(
        _ConstantThinkPolicy(think_s=12.0),
        opp,
        rung,
        tc_short,
        model_color=chess.WHITE,
        starting_fen="4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        max_plies=10,
        seed=0,
    )
    assert res_insuff.termination == "time_insufficient"
    assert res_insuff.model_score == 0.5
    assert res_insuff.result == "1/2-1/2"
    assert res_insuff.model_clock_final == 0.0

    # 4. Resignation above threshold ends game immediately as a model loss.
    resign_policy = _ConstantThinkPolicy(think_s=1.0, resign_prob=0.92)
    res_resign = play_gauntlet_game(
        resign_policy,
        opp,
        rung,
        tc_inc,
        model_color=chess.BLACK,
        resign_threshold=0.85,
        max_plies=20,
        seed=0,
    )
    assert res_resign.termination == "resign"
    assert res_resign.model_score == 0.0
    assert res_resign.result == "1-0"

    # 5. run_gauntlet alternates white/black across games_per_rung.
    batch = run_gauntlet(
        fast_policy,
        opp,
        [rung],
        tc_inc,
        games_per_rung=2,
        max_plies=4,
        seed=5,
    )
    assert len(batch) == 2
    assert [g.model_color for g in batch] == ["white", "black"]
