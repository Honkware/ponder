from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import chess
import numpy as np
import pytest

from ponder.eval.forensics import CandidateEval
from ponder.models.coaching import (
    BellmanIntervention,
    ClockFragilityReport,
    HorizonTrapBreakdown,
    PlayerCoachingProfile,
    advance_position,
    analyze_horizon_trap,
    assess_clock_fragility,
    build_player_coaching_profile,
    compute_bellman_interventions,
    eval_fn_from_uci,
    jensen_shannon_divergence,
)
from ponder.models.sys2.style import (
    HAS_TORCH,
    STYLE_DIM,
    STYLE_RAW_DIM,
    STYLE_RAW_NAMES,
    GradReverse,
    PlayerStyleEncoder,
    TorchPlayerStyleEncoder,
    aggregate_player_style_stats,
    evaluate_elo_leakage_r2,
    extract_move_style_stats,
    fit_elo_disentangled_projection,
    train_style_encoder,
)
from ponder.schema import EvalPosition, GameRecord, Prediction, clock_bucket, extract_position, game_phase


def _pos_from_fen(
    fen: str,
    target_move: str,
    *,
    ply: int = 10,
    self_elo: int = 1600,
    opp_elo: int = 1600,
    tc_base: int = 600,
    tc_inc: int = 0,
    self_clock: float | None = 450.0,
    opp_clock: float | None = 460.0,
    target_think_s: float | None = 3.0,
    game_id: str = "g_test",
) -> EvalPosition:
    board = chess.Board(fen)
    clk_band = None if self_clock is None else clock_bucket(self_clock, tc_base)
    under_30 = None if self_clock is None else (self_clock < 30.0)
    return EvalPosition(
        game_id=game_id,
        month="2026-09",
        ply=ply,
        fen=board.fen(),
        moves_prefix=(),
        clocks_prefix=(),
        think_prefix=(),
        target_move=target_move,
        target_think_s=target_think_s,
        target_resign=(target_move == ""),
        mover_outcome=1,
        self_elo=self_elo,
        opp_elo=opp_elo,
        tc_base=tc_base,
        tc_inc=tc_inc,
        self_clock_before=self_clock,
        opp_clock_before=opp_clock,
        speed="rapid_10_0",
        clock_band=clk_band,
        think_band=None,
        under_30s=under_30,
        phase=game_phase(board, ply),
    )


def test_style_constants_and_move_extraction_signals() -> None:
    assert STYLE_DIM == 32
    assert STYLE_RAW_DIM == 24
    assert len(STYLE_RAW_NAMES) == STYLE_RAW_DIM

    # Center opening pawn push with rapid think time.
    pos_e4 = _pos_from_fen(
        chess.STARTING_FEN,
        "e2e4",
        ply=0,
        target_think_s=0.8,
        self_clock=600.0,
    )
    v_e4 = extract_move_style_stats(pos_e4, sf_wp_drop=0.01)
    assert v_e4.shape == (STYLE_RAW_DIM,)
    assert v_e4.dtype == np.float32
    assert v_e4[0] == 0.0  # not capture
    assert v_e4[3] == 1.0  # pawn push
    assert v_e4[4] == 1.0  # center square e4
    assert v_e4[5] == 0.0  # not flank
    assert v_e4[15] == 1.0  # rapid move < 1.5s
    assert v_e4[16] == 0.0  # not long think
    assert math.isclose(float(v_e4[17]), 1.0, abs_tol=1e-6)  # clock_frac
    assert v_e4[18] == 0.0  # not under 30s
    assert v_e4[20] == 0.0  # not blunder
    assert v_e4[23] == 1.0  # opening

    # Early castling with long think and critical clock + blunder + piece drop.
    castle_fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    pos_castle = _pos_from_fen(
        castle_fen,
        "e1g1",
        ply=8,
        target_think_s=12.0,
        self_clock=20.0,
    )
    v_castle = extract_move_style_stats(pos_castle, sf_wp_drop=0.35, is_piece_drop=True)
    assert v_castle[6] == 1.0  # early castle
    assert v_castle[16] == 1.0  # long think > 7s
    assert v_castle[18] == 1.0  # under 30s
    assert math.isclose(float(v_castle[19]), 0.35, abs_tol=1e-6)
    assert v_castle[20] == 1.0  # blunder (> 0.20)
    assert v_castle[21] == 1.0  # piece drop

    # Queen trade + check + sacrifice-like capture onto defended f7.
    qtrade_fen = "rnb1kbnr/ppp1pppp/8/3q4/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 4"
    pos_qtrade = _pos_from_fen(qtrade_fen, "d1d5", ply=6)
    v_qt = extract_move_style_stats(pos_qtrade)
    assert v_qt[0] == 1.0  # capture
    assert v_qt[1] == 1.0  # queen trade

    sac_fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    pos_sac = _pos_from_fen(sac_fen, "c4f7", ply=8)
    v_sac = extract_move_style_stats(pos_sac)
    assert v_sac[0] == 1.0  # capture
    assert v_sac[2] == 1.0  # check
    assert v_sac[9] == 1.0  # bishop takes pawn defended by king

    # Terminal resign (empty target_move) stays finite without error.
    pos_resign = _pos_from_fen(chess.STARTING_FEN, "", ply=30, self_clock=15.0)
    v_resign = extract_move_style_stats(pos_resign)
    assert v_resign.shape == (STYLE_RAW_DIM,)
    assert np.all(np.isfinite(v_resign))
    assert v_resign[18] == 1.0

    # Illegal move raises ValueError.
    bad_pos = _pos_from_fen(chess.STARTING_FEN, "e2e5", ply=0)
    with pytest.raises(ValueError):
        extract_move_style_stats(bad_pos)


def test_aggregate_and_encoder_confidence_and_serialization(tmp_path: Path) -> None:
    empty_summary, empty_conf = aggregate_player_style_stats([])
    assert empty_summary.shape == (STYLE_RAW_DIM,)
    assert np.allclose(empty_summary, 0.0)
    assert empty_conf == 0.0

    encoder = PlayerStyleEncoder(dim=STYLE_DIM, seed=7)
    z_zero = encoder.encode(empty_summary, confidence=empty_conf)
    assert z_zero.shape == (STYLE_DIM,)
    assert np.allclose(z_zero, 0.0)

    rng = np.random.default_rng(42)
    moves_60 = [rng.uniform(0.0, 1.0, size=STYLE_RAW_DIM).astype(np.float32) for _ in range(60)]
    summary, conf = aggregate_player_style_stats(moves_60)
    assert math.isclose(conf, 60.0 / 80.0, abs_tol=1e-12)
    assert np.allclose(summary, np.mean(np.vstack(moves_60), axis=0), atol=1e-6)

    z = encoder.encode(summary, confidence=conf)
    assert z.shape == (STYLE_DIM,)
    assert z.dtype == np.float32
    assert math.isclose(float(np.linalg.norm(z)), conf, abs_tol=1e-5)

    z_moves = encoder.encode_moves(moves_60)
    assert np.allclose(z, z_moves, atol=1e-6)

    z_batch = encoder.encode_batch(np.vstack([summary, summary]), confidences=np.array([conf, 0.0]))
    assert np.allclose(z_batch[0], z, atol=1e-6)
    assert np.allclose(z_batch[1], 0.0)

    save_path = tmp_path / "style_encoder.json"
    encoder.save(save_path)
    loaded = PlayerStyleEncoder.load(save_path)
    assert np.allclose(loaded.encode(summary, confidence=conf), z, atol=1e-6)


def test_elo_disentangled_projection_passes_gate2_and_preserves_archetypes() -> None:
    rng = np.random.default_rng(123)
    n_players = 400
    elos = rng.uniform(800.0, 2600.0, size=n_players)
    elo_z = (elos - np.mean(elos)) / np.std(elos)

    # Independent player style archetypes: aggressive/positional and fast/slow.
    arch_aggr = rng.choice([-1.0, 1.0], size=n_players)
    arch_pace = rng.choice([-1.0, 1.0], size=n_players)

    elo_w1 = rng.normal(0.0, 0.9, size=STYLE_RAW_DIM)
    elo_w2 = rng.normal(0.0, 0.35, size=STYLE_RAW_DIM)
    elo_w3 = rng.normal(0.0, 0.15, size=STYLE_RAW_DIM)

    style_dir_aggr = np.zeros(STYLE_RAW_DIM)
    style_dir_aggr[[0, 2, 7, 9, 10]] = [1.0, 1.0, 0.8, 0.9, 0.8]
    style_dir_aggr[[1, 6, 11]] = [-0.9, -0.8, -0.7]

    style_dir_pace = np.zeros(STYLE_RAW_DIM)
    style_dir_pace[[14, 16, 17]] = [1.0, 1.0, -0.6]
    style_dir_pace[[15, 18]] = [-1.0, 0.5]

    X = (
        elo_z[:, None] * elo_w1[None, :]
        + (elo_z[:, None] ** 2) * elo_w2[None, :]
        + (elo_z[:, None] ** 3) * elo_w3[None, :]
        + arch_aggr[:, None] * style_dir_aggr[None, :]
        + arch_pace[:, None] * style_dir_pace[None, :]
        + rng.normal(0.0, 0.25, size=(n_players, STYLE_RAW_DIM))
    )

    # Raw 24-d behavioral stats strongly leak Elo.
    raw_r2 = evaluate_elo_leakage_r2(X, elos, train_frac=0.7, seed=0)
    assert raw_r2 > 0.70

    # Fit nullspace projection strictly on first 200 players; evaluate on 200 held-out players.
    encoder = fit_elo_disentangled_projection(X[:200], elos[:200], dim=STYLE_DIM, seed=0)
    Z_test = encoder.encode_batch(X[200:], confidences=0.75)
    assert Z_test.shape == (200, STYLE_DIM)

    # Gate 2 requirement: held-out linear Ridge probe R^2 < 0.15.
    heldout_r2 = evaluate_elo_leakage_r2(Z_test, elos[200:], train_frac=0.7, seed=1)
    assert heldout_r2 < 0.15

    # Verify Elo-orthogonal behavioral archetypes remain clearly separated in 32-d space.
    unit_z = Z_test / np.linalg.norm(Z_test, axis=1, keepdims=True)
    aggr_test = arch_aggr[200:]
    pos_centroid = np.mean(unit_z[aggr_test > 0], axis=0)
    neg_centroid = np.mean(unit_z[aggr_test < 0], axis=0)
    cos_between = float(
        np.dot(pos_centroid, neg_centroid)
        / (np.linalg.norm(pos_centroid) * np.linalg.norm(neg_centroid))
    )
    assert cos_between < 0.0


def test_optional_torch_guard_or_grl_training() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, STYLE_RAW_DIM))
    elos = np.linspace(1000.0, 2200.0, 80) + rng.normal(0.0, 40.0, size=80)
    X[:, 19] += (elos - 1600.0) / 300.0

    if not HAS_TORCH:
        with pytest.raises(ImportError):
            train_style_encoder(X, elos)
        with pytest.raises(ImportError):
            TorchPlayerStyleEncoder()
        with pytest.raises(ImportError):
            GradReverse.apply(None, 1.0)
    else:
        import torch

        x_leaf = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        y_rev = GradReverse.apply(x_leaf, 2.5)
        (y_rev * torch.tensor([2.0, 1.0, -1.0])).sum().backward()
        assert x_leaf.grad is not None
        assert np.allclose(x_leaf.grad.numpy(), np.array([-5.0, -2.5, 2.5]), atol=1e-6)

        enc = train_style_encoder(X, elos, epochs=80, seed=0)
        z = enc.encode_batch(X, confidences=1.0)
        assert z.shape == (80, STYLE_DIM)
        assert evaluate_elo_leakage_r2(z, elos, seed=0) < 0.15


def test_coaching_dataclasses_frozen_and_json_serializable() -> None:
    bi = BellmanIntervention(
        move_uci="e2e4",
        q_human=0.62,
        q_engine=0.55,
        practical_edge=0.07,
        human_prior_prob=0.45,
        recommended_tag="practical_best",
    )
    ht = HorizonTrapBreakdown(
        move_uci="f3g5",
        category="practical_trap",
        wp_by_horizon={1: 0.65, 2: 0.60, 4: 0.42},
        max_drop_horizon=4,
        trap_score=0.14,
        summary="Move f3g5 sets a practical trap at depth 4.",
    )
    cf = ClockFragilityReport(
        js_divergence_90_to_5=0.28,
        top1_move_comfortable="e2e4",
        top1_move_critical="h2h3",
        top1_flipped=True,
        expected_blunder_rate_comfortable=0.05,
        expected_blunder_rate_critical=0.35,
        blunder_rate_delta=0.30,
        fragility_level="high",
    )
    prof = PlayerCoachingProfile(
        player_id="alice",
        n_moves=60,
        style_vector=[0.0] * STYLE_DIM,
        blunder_rate=0.12,
        piece_drop_share=0.5,
        tactical_oversight_share=0.5,
        critical_clock_blunder_rate=0.25,
        phase_accuracy={"opening": 0.94, "middlegame": 0.87, "endgame": 0.82},
        top_weaknesses=["endgame_accuracy: lowest accuracy phase (0.82)"],
    )

    for obj in (bi, ht, cf, prof):
        payload = json.dumps(obj.to_dict())
        assert payload.isascii()
        parsed = json.loads(payload)
        assert isinstance(parsed, dict)

    with pytest.raises(FrozenInstanceError):
        bi.move_uci = "d2d4"  # type: ignore[misc]
    with pytest.raises(ValueError):
        BellmanIntervention("e2e4", 0.5, 0.5, 0.0, 0.5, "unknown_tag")
    with pytest.raises(ValueError):
        HorizonTrapBreakdown("e2e4", "bad_cat", {1: 0.5}, None, 0.0, "ok")
    with pytest.raises(ValueError):
        ClockFragilityReport(0.0, "e2e4", "e2e4", False, 0.0, 0.0, 0.0, "extreme")
    with pytest.raises(ValueError):
        PlayerCoachingProfile("p", 1, [0.0] * 10, 0.0, 0.0, 0.0, 0.0, {}, [])


def test_bellman_interventions_exact_expectation_and_all_tags() -> None:
    root_pos = _pos_from_fen(chess.STARTING_FEN, "e2e4", ply=0)
    # Candidate moves:
    # - d2d4: practical_best (q_engine=0.66, q_human=0.74 -> practical_edge=+0.08)
    # - e2e4: engine_only_fragile (q_engine=0.70, q_human=0.52 -> practical_edge=-0.18)
    # - g1f3: solid (q_engine=0.63, q_human=0.66 -> practical_edge=+0.03)
    # - f2f3: human_blunder (q_engine=0.35, q_human=0.30 -> practical_edge=-0.05)
    after_e4 = advance_position(root_pos, "e2e4").fen
    after_d4 = advance_position(root_pos, "d2d4").fen
    after_nf3 = advance_position(root_pos, "g1f3").fen
    after_f3 = advance_position(root_pos, "f2f3").fen

    s2_values: dict[str, float] = {
        advance_position(advance_position(root_pos, "e2e4"), "e7e5").fen: 0.40,
        advance_position(advance_position(root_pos, "e2e4"), "c7c5").fen: 0.70,
        advance_position(advance_position(root_pos, "d2d4"), "d7d5").fen: 0.74,
        advance_position(advance_position(root_pos, "g1f3"), "d7d5").fen: 0.66,
        advance_position(advance_position(root_pos, "f2f3"), "e7e5").fen: 0.30,
    }

    def policy_fn(pos: EvalPosition) -> Prediction:
        if pos.fen == root_pos.fen:
            return Prediction(
                move_probs={"e2e4": 0.40, "d2d4": 0.30, "g1f3": 0.20, "f2f3": 0.10},
                wdl=(0.50, 0.20, 0.30),
            )
        if pos.fen == after_e4:
            # Expected value = 0.6 * 0.40 + 0.4 * 0.70 = 0.52.
            return Prediction(move_probs={"e7e5": 0.60, "c7c5": 0.40}, wdl=(0.4, 0.2, 0.4))
        if pos.fen == after_d4:
            return Prediction(move_probs={"d7d5": 1.0}, wdl=(0.2, 0.2, 0.6))
        if pos.fen == after_nf3:
            return Prediction(move_probs={"d7d5": 1.0}, wdl=(0.3, 0.2, 0.5))
        if pos.fen == after_f3:
            return Prediction(move_probs={"e7e5": 1.0}, wdl=(0.7, 0.1, 0.2))
        v = s2_values[pos.fen]
        return Prediction(move_probs={"a2a3": 1.0}, wdl=(v, 0.0, 1.0 - v))

    def eval_fn(board: chess.Board, *, depth: int | None = None, multipv: int = 1) -> list[CandidateEval]:
        cands = [
            CandidateEval("e2e4", 80, None, 0.70),
            CandidateEval("d2d4", 60, None, 0.66),
            CandidateEval("g1f3", 45, None, 0.63),
            CandidateEval("f2f3", -150, None, 0.35),
        ]
        return cands[:multipv]

    results = compute_bellman_interventions(
        root_pos,
        policy_fn,
        eval_fn,
        candidate_moves=("e2e4", "d2d4", "g1f3", "f2f3"),
    )
    assert [r.move_uci for r in results] == ["d2d4", "g1f3", "e2e4", "f2f3"]
    by_mv = {r.move_uci: r for r in results}

    assert math.isclose(by_mv["e2e4"].q_human, 0.52, abs_tol=1e-9)
    assert math.isclose(by_mv["e2e4"].q_engine, 0.70, abs_tol=1e-9)
    assert math.isclose(by_mv["e2e4"].practical_edge, -0.18, abs_tol=1e-9)
    assert by_mv["e2e4"].recommended_tag == "engine_only_fragile"

    assert by_mv["d2d4"].recommended_tag == "practical_best"
    assert math.isclose(by_mv["d2d4"].practical_edge, 0.08, abs_tol=1e-9)
    assert by_mv["g1f3"].recommended_tag == "solid"
    assert by_mv["f2f3"].recommended_tag == "human_blunder"


def test_horizon_trap_breakdown_all_five_categories() -> None:
    root_pos = _pos_from_fen(chess.STARTING_FEN, "e2e4", ply=0)
    after_e4 = advance_position(root_pos, "e2e4").fen

    def _make_eval(move_wp_by_depth: dict[int, float], opp_reply_wps: dict[str, float]):
        def eval_fn(board: chess.Board, *, depth: int | None = None, multipv: int = 1) -> list[CandidateEval]:
            d = 4 if depth is None else depth
            if board.fen() == root_pos.fen:
                return [CandidateEval("e2e4", 20, None, 0.55)]
            if board.fen() == after_e4:
                opp_best = 1.0 - move_wp_by_depth[d]
                if multipv == 1:
                    return [CandidateEval("e7e5", 0, None, opp_best)]
                rows = [
                    CandidateEval(mv, int((wp - 0.5) * 400), None, wp)
                    for mv, wp in opp_reply_wps.items()
                ]
                rows.sort(key=lambda c: -c.wdl_expected)
                return rows[:multipv]
            return [CandidateEval(next(iter(board.legal_moves)).uci(), 0, None, 0.50)]

        return eval_fn

    def opp_spots_refutation(pos: EvalPosition) -> Prediction:
        return Prediction(move_probs={"e7e5": 0.90, "a7a6": 0.10})

    def opp_falls_for_trap(pos: EvalPosition) -> Prediction:
        return Prediction(move_probs={"e7e5": 0.20, "a7a6": 0.80})

    # 1. 1-ply blunder
    b1 = analyze_horizon_trap(
        root_pos,
        "e2e4",
        _make_eval({1: 0.25, 2: 0.24, 3: 0.24, 4: 0.24}, {"e7e5": 0.76, "a7a6": 0.40}),
        policy_fn=opp_spots_refutation,
        horizons=(1, 2, 3, 4),
    )
    assert b1.category == "1_ply_blunder"
    assert b1.max_drop_horizon == 1
    assert b1.summary.isascii()

    # 2. Short tactic (2-3 ply)
    b2 = analyze_horizon_trap(
        root_pos,
        "e2e4",
        _make_eval({1: 0.54, 2: 0.52, 3: 0.25, 4: 0.24}, {"e7e5": 0.76, "a7a6": 0.45}),
        policy_fn=opp_spots_refutation,
        horizons=(1, 2, 3, 4),
    )
    assert b2.category == "short_tactic_2_3ply"
    assert b2.max_drop_horizon == 3

    # 3. Deep calculation (4+ ply)
    b3 = analyze_horizon_trap(
        root_pos,
        "e2e4",
        _make_eval({1: 0.55, 2: 0.54, 3: 0.52, 4: 0.25}, {"e7e5": 0.75, "a7a6": 0.40}),
        policy_fn=opp_spots_refutation,
        horizons=(1, 2, 3, 4),
    )
    assert b3.category == "deep_calculation_4plus"
    assert b3.max_drop_horizon == 4

    # 4. Practical trap: looks strong at 1-ply (0.65), refuted at 4-ply (0.35),
    # and human opponent plays losing reply a7a6 with probability 0.80 -> trap_score = 0.30 * 0.80 = 0.24.
    b4 = analyze_horizon_trap(
        root_pos,
        "e2e4",
        _make_eval({1: 0.65, 2: 0.62, 3: 0.58, 4: 0.35}, {"e7e5": 0.65, "a7a6": 0.30}),
        policy_fn=opp_falls_for_trap,
        horizons=(1, 2, 3, 4),
    )
    assert b4.category == "practical_trap"
    assert math.isclose(b4.trap_score, 0.30 * 0.80, abs_tol=1e-9)

    # 5. Sound move
    b5 = analyze_horizon_trap(
        root_pos,
        "e2e4",
        _make_eval({1: 0.55, 2: 0.54, 3: 0.55, 4: 0.54}, {"e7e5": 0.46, "a7a6": 0.40}),
        policy_fn=opp_spots_refutation,
        horizons=(1, 2, 3, 4),
    )
    assert b5.category == "sound"
    assert b5.max_drop_horizon is None
    assert b5.trap_score == 0.0


def test_clock_fragility_low_moderate_and_high() -> None:
    pos = _pos_from_fen(chess.STARTING_FEN, "e2e4", ply=0, tc_base=600)
    move_classes = {"e2e4": "best", "d2d4": "good", "f2f3": "blunder"}

    def invariant_policy(p: EvalPosition) -> Prediction:
        return Prediction(move_probs={"e2e4": 0.70, "d2d4": 0.25, "f2f3": 0.05})

    low = assess_clock_fragility(pos, invariant_policy, move_classes=move_classes)
    assert math.isclose(low.js_divergence_90_to_5, 0.0, abs_tol=1e-12)
    assert low.top1_move_comfortable == "e2e4"
    assert low.top1_move_critical == "e2e4"
    assert low.top1_flipped is False
    assert math.isclose(low.blunder_rate_delta, 0.0, abs_tol=1e-12)
    assert low.fragility_level == "low"

    def fragile_policy(p: EvalPosition) -> Prediction:
        if p.clock_band == "critical":
            return Prediction(move_probs={"e2e4": 0.20, "d2d4": 0.20, "f2f3": 0.60})
        return Prediction(move_probs={"e2e4": 0.75, "d2d4": 0.20, "f2f3": 0.05})

    high = assess_clock_fragility(pos, fragile_policy, move_classes=move_classes)
    assert high.js_divergence_90_to_5 > 0.20
    assert high.top1_move_comfortable == "e2e4"
    assert high.top1_move_critical == "f2f3"
    assert high.top1_flipped is True
    assert math.isclose(high.expected_blunder_rate_comfortable, 0.05, abs_tol=1e-9)
    assert math.isclose(high.expected_blunder_rate_critical, 0.60, abs_tol=1e-9)
    assert math.isclose(high.blunder_rate_delta, 0.55, abs_tol=1e-9)
    assert high.fragility_level == "high"

    # Also verify eval_fn path without precomputed move_classes.
    def mock_eval(board: chess.Board, *, depth: int | None = None, multipv: int = 1) -> list[CandidateEval]:
        return [
            CandidateEval("e2e4", 30, None, 0.56),
            CandidateEval("d2d4", 20, None, 0.54),
            CandidateEval("f2f3", -350, None, 0.22),
        ][:multipv]

    high_via_eval = assess_clock_fragility(pos, fragile_policy, eval_fn=mock_eval)
    assert high_via_eval.fragility_level == "high"
    assert math.isclose(high_via_eval.blunder_rate_delta, 0.55, abs_tol=1e-9)

    assert math.isclose(jensen_shannon_divergence({"a": 1.0}, {"b": 1.0}), 1.0, abs_tol=1e-12)


def test_player_coaching_profile_precomputed_and_eval_driven() -> None:
    empty = build_player_coaching_profile("empty_user", [])
    assert empty.n_moves == 0
    assert len(empty.style_vector) == STYLE_DIM
    assert all(v == 0.0 for v in empty.style_vector)
    assert empty.phase_accuracy == {}
    assert empty.top_weaknesses == []

    game = GameRecord(
        game_id="g_prof",
        month="2026-09",
        white="bob",
        black="carol",
        white_elo=1550,
        black_elo=1540,
        tc_base=600,
        tc_inc=0,
        result="0-1",
        termination="normal",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"),
        clocks_after=(600.0, 600.0, 595.0, 590.0, 25.0, 580.0, 18.0, 570.0),
    )
    white_positions = [extract_position(game, ply) for ply in (0, 2, 4, 6)]
    # Add an endgame position under critical clock.
    endgame_pos = _pos_from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 40", "e2e4", ply=78, self_clock=12.0)
    all_positions = white_positions + [endgame_pos]

    drops = [0.01, 0.02, 0.30, 0.05, 0.40]
    btypes = [None, None, "piece_drop", None, "tactical_oversight"]

    profile = build_player_coaching_profile(
        "bob",
        all_positions,
        move_wp_drops=drops,
        blunder_types=btypes,
    )
    assert profile.player_id == "bob"
    assert profile.n_moves == 5
    assert len(profile.style_vector) == STYLE_DIM
    expected_conf = 5.0 / 25.0
    assert math.isclose(float(np.linalg.norm(profile.style_vector)), expected_conf, abs_tol=1e-5)
    assert math.isclose(profile.blunder_rate, 2.0 / 5.0, abs_tol=1e-9)
    assert math.isclose(profile.piece_drop_share, 0.5, abs_tol=1e-9)
    assert math.isclose(profile.tactical_oversight_share, 0.5, abs_tol=1e-9)
    # Critical clock plies: ply 6 (self_clock_before=25s -> not blunder) and endgame (12s -> blunder).
    assert math.isclose(profile.critical_clock_blunder_rate, 0.5, abs_tol=1e-9)
    assert "opening" in profile.phase_accuracy
    assert "endgame" in profile.phase_accuracy
    assert profile.phase_accuracy["endgame"] < profile.phase_accuracy["opening"]
    assert len(profile.top_weaknesses) >= 1
    assert all(w.isascii() for w in profile.top_weaknesses)

    # Verify eval_fn + UciEvaluator bridge automatically diagnoses a 1-ply hanging queen piece drop.
    hang_fen = "4k3/8/8/3r4/8/8/3Q4/4K3 w - - 0 30"
    hang_pos = _pos_from_fen(hang_fen, "d2d4", ply=60, self_clock=20.0)

    class _StubUci:
        def evaluate(self, board: chess.Board, *, nodes: int, multipv: int = 1) -> list[CandidateEval]:
            if board.turn == chess.WHITE:
                return [CandidateEval("d2e2", 400, None, 0.85)]
            # After White plays d2d4, Black plays d5d4 capturing the undefended queen.
            return [CandidateEval("d5d4", 450, None, 0.90)]

    eval_bridge = eval_fn_from_uci(_StubUci(), base_nodes=100)
    auto_prof = build_player_coaching_profile("carol", [hang_pos], eval_fn=eval_bridge)
    assert math.isclose(auto_prof.blunder_rate, 1.0, abs_tol=1e-9)
    assert math.isclose(auto_prof.piece_drop_share, 1.0, abs_tol=1e-9)
    assert math.isclose(auto_prof.tactical_oversight_share, 0.0, abs_tol=1e-9)
