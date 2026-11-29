from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from colab.common import parse_install_hint
from colab.phase1_gauntlet import gauntlet_result_to_pgn
from colab.phase1_score import prediction_to_row, write_predictions_parquet
from ponder.eval.adapters.allie import (
    MAX_MOVES_PLIES,
    AllieAdapter,
    allie_calibration_beta,
    allie_format_index,
    allie_kl_tilt,
    allie_log_odds_from_child_wdl,
    allie_resign_prob,
    prepare_allie_inputs,
)
from ponder.eval.adapters.base import (
    ADAPTER_REGISTRY,
    ModelAdapter,
    available_adapters,
    board_from_position,
    get_install_hint,
    load_adapter,
    normalize_legal_probs,
)
from ponder.eval.adapters.dsc import (
    dsc_rating_system_and_venue,
    dsc_time_control,
    prepare_dsc_input,
)
from ponder.eval.adapters.maia3 import (
    DEFAULT_MAIA3_79M_CALIBRATION,
    build_maia3_history_tokens,
    decode_maia3_outputs,
    get_all_possible_moves,
    load_calibration_table,
    lookup_calibration,
    mirror_move,
    resolve_maia3_elos_and_temp,
)
from ponder.eval.adapters.matilda import (
    HISTORY_PLIES as MATILDA_HISTORY_PLIES,
    MatildaAdapter,
    matilda_history_fens,
    prepare_matilda_inputs,
)
from ponder.eval.adapters.otter import (
    HISTORY_K as OTTER_HISTORY_K,
    OtterAdapter,
    otter_canonicalize_history,
    otter_clock_fraction,
    otter_elo_to_bucket,
    otter_time_control_to_bucket,
    prepare_otter_inputs,
)
from ponder.eval.adapters.temporal import (
    NUM_TIME_BINS,
    TemporalAdapter,
    collate_temporal_batch,
    decode_temporal_outputs,
    encode_temporal_position,
    format_temporal_time_history,
    temporal_move_think_s,
)
from ponder.eval.gauntlet import GauntletGameResult, TimeControl
from ponder.schema import EvalPosition, GameRecord, Prediction, extract_position

SAMPLE_MOVES = (
    "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6",
    "b1c3", "a7a6", "c1e3", "e7e5", "d4b3", "c8e6", "f2f3", "f8e7",
    "d1d2", "e8g8", "e1c1", "b8d7", "g2g4", "b7b5", "h1g1", "b5b4",
)
SAMPLE_CLOCKS = (
    180.0, 180.0, 179.0, 178.0, 177.0, 176.0, 174.0, 172.0,
    170.0, 168.0, 165.0, 162.0, 158.0, 155.0, 150.0, 146.0,
    142.0, 138.0, 133.0, 129.0, 124.0, 120.0, 115.0, 110.0,
)


def _make_game(
    *,
    game_id: str = "g_test_01",
    white_elo: int = 2150,
    black_elo: int = 2050,
    tc_base: int = 180,
    tc_inc: int = 2,
    clocks: tuple[float, ...] = SAMPLE_CLOCKS,
    venue: str = "lichess",
) -> GameRecord:
    return GameRecord(
        game_id=game_id,
        month="2026-09",
        white="alice",
        black="bob",
        white_elo=white_elo,
        black_elo=black_elo,
        tc_base=tc_base,
        tc_inc=tc_inc,
        result="1-0",
        termination="normal",
        moves=SAMPLE_MOVES,
        clocks_after=clocks,
        venue=venue,
    )


def _pos_at(ply: int, **game_kwargs) -> EvalPosition:
    game = _make_game(**game_kwargs)
    return extract_position(game, ply)


def test_normalize_legal_probs_masks_and_sums_to_one() -> None:
    board = chess.Board()
    raw = {"e2e4": 0.6, "d2d4": 0.2, "e1e8": 9.0, "g1f3": float("nan"), "b1c3": -1.0}
    probs = normalize_legal_probs(board, raw)

    legal_set = {m.uci() for m in board.legal_moves}
    assert set(probs.keys()) == legal_set
    assert "e1e8" not in probs
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(probs["e2e4"], 0.75, abs_tol=1e-12)
    assert math.isclose(probs["d2d4"], 0.25, abs_tol=1e-12)
    assert probs["g1f3"] == 0.0
    assert list(probs.keys())[:2] == ["e2e4", "d2d4"]


def test_normalize_legal_probs_uniform_fallback_and_terminal() -> None:
    board = chess.Board()
    probs = normalize_legal_probs(board, {"a1a8": 1.0, "e2e4": 0.0})
    n_legal = board.legal_moves.count()
    assert len(probs) == n_legal
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-12)
    assert all(math.isclose(p, 1.0 / n_legal, abs_tol=1e-12) for p in probs.values())

    mate = chess.Board()
    for mv in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mate.push_uci(mv)
    assert mate.is_checkmate()
    assert normalize_legal_probs(mate, {"e1f2": 1.0}) == {}


def test_registry_and_lazy_imports_without_heavy_deps() -> None:
    heavy_modules = {"torch", "transformers", "onnxruntime", "maia3", "otter_chess", "chessds_dsc", "matilda_uci"}
    already_loaded = heavy_modules.intersection(sys.modules)

    keys = available_adapters()
    assert set(keys) == set(ADAPTER_REGISTRY.keys())
    for key in keys:
        hint = get_install_hint(key)
        assert hint.startswith("pip install ")
        adapter = load_adapter(key, device="cpu")
        assert isinstance(adapter, ModelAdapter)
        assert adapter.name

    newly_loaded = heavy_modules.intersection(sys.modules) - already_loaded
    assert newly_loaded == set(), f"lazy adapter init imported heavy deps: {newly_loaded}"

    with pytest.raises(KeyError):
        load_adapter("nonexistent_model_xyz", device="cpu")


def test_allie_preprocessing_resign_and_calibration() -> None:
    pos_white = _pos_at(10)  # even ply: white to move (2150 vs 2050)
    pos_black = _pos_at(11)  # odd ply: black to move (self=2050, opp=2150)

    inp_w = prepare_allie_inputs(pos_white)
    assert inp_w["moves"] == list(SAMPLE_MOVES[:10])
    assert (inp_w["white_elo"], inp_w["black_elo"]) == (2150, 2050)
    assert inp_w["time_control"] == (180, 2)
    assert inp_w["clocks"] == [int(round(c)) for c in SAMPLE_CLOCKS[:10]]

    inp_b = prepare_allie_inputs(pos_black)
    assert (inp_b["white_elo"], inp_b["black_elo"]) == (2150, 2050)
    assert len(inp_b["clocks"]) == 11

    pos_noclk = _pos_at(10, clocks=())
    assert prepare_allie_inputs(pos_noclk)["clocks"] is None

    too_long = EvalPosition(
        **{**pos_white.to_dict(), "moves_prefix": ("e2e4",) * (MAX_MOVES_PLIES + 1)}
    )
    with pytest.raises(ValueError):
        prepare_allie_inputs(too_long)

    assert allie_format_index("bullet") == 0
    assert allie_format_index("blitz") == 1
    assert allie_format_index("rapid_10_0") == 2
    assert allie_format_index("classical") == 3

    assert allie_resign_prob((0.01, 0.01, 0.98), ply=10, elo=2000, speed="blitz", clock_s=100.0, tc_base=180) == 0.0
    assert allie_resign_prob((0.50, 0.20, 0.30), ply=40, elo=2000, speed="blitz", clock_s=100.0, tc_base=180) == 0.0
    p_resign = allie_resign_prob((0.005, 0.005, 0.99), ply=40, elo=2200, speed="rapid_10_0", clock_s=200.0, tc_base=600)
    assert 0.0 < p_resign < 1.0

    b_low = allie_calibration_beta(1200, 3.0, "blitz")
    b_high = allie_calibration_beta(2400, 3.0, "blitz")
    assert b_high > b_low > 0.0
    assert allie_log_odds_from_child_wdl((0.1, 0.2, 0.7)) > 0.0  # child loss = mover win
    tilted = allie_kl_tilt({"e2e4": 0.5, "d2d4": 0.5}, {"e2e4": 1.0, "d2d4": -1.0}, beta=0.5)
    assert tilted["e2e4"] > tilted["d2d4"]
    assert math.isclose(sum(tilted.values()), 1.0, abs_tol=1e-12)


def test_allie_adapter_kv_ordering_and_calibrated_mode() -> None:
    call_log: list[tuple[int, int]] = []

    class FakeAllieModel:
        def analyze(self, moves=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None):
            call_log.append((len(moves), white_elo))
            board = chess.Board()
            for mv in moves:
                board.push_uci(mv)
            legal = sorted(m.uci() for m in board.legal_moves)
            probs = {m: (2.0 if i == 0 else 1.0) for i, m in enumerate(legal)}
            tot = sum(probs.values())
            probs = {m: v / tot for m, v in probs.items()}
            # Give the 2nd move a much better child WDL for mover (higher child loss)
            if white_elo == 3000 and len(moves) > 0:
                is_second = moves[-1] == "c1e3"
                wdl = (0.05, 0.05, 0.90) if is_second else (0.70, 0.15, 0.15)
            else:
                wdl = (0.45, 0.25, 0.30)
            return {"moves": probs, "wdl": wdl, "think_time": 4.0 if len(moves) >= 2 else None}

    p12 = _pos_at(12)
    p8 = _pos_at(8)
    p10 = _pos_at(10)
    adapter = AllieAdapter(mode="raw", model=FakeAllieModel())
    preds = adapter.predict_batch([p12, p8, p10])
    assert len(preds) == 3
    # Internal calls for same game_id must execute in ascending ply order (8, 10, 12) for KV reuse
    assert [n for n, _ in call_log] == [8, 10, 12]
    # Returned predictions must align with original caller order [p12, p8, p10]
    for pos, pred in zip([p12, p8, p10], preds):
        b = board_from_position(pos)
        assert set(pred.move_probs.keys()) == {m.uci() for m in b.legal_moves}
        assert math.isclose(sum(pred.move_probs.values()), 1.0, abs_tol=1e-12)
        assert pred.think_s == 4.0

    cal_adapter = AllieAdapter(mode="calibrated_pikl", top_k_search=4, model=FakeAllieModel())
    cal_pred = cal_adapter.predict(p10)
    assert math.isclose(sum(cal_pred.move_probs.values()), 1.0, abs_tol=1e-12)
    assert cal_pred.wdl == (0.45, 0.25, 0.30)


def test_maia3_history_windowing_calibration_and_decoding() -> None:
    all_moves = get_all_possible_moves()
    assert len(all_moves) == 4352
    moves_dict = {m: i for i, m in enumerate(all_moves)}

    # Short prefix (ply=3 < 8): left-padded with initial board
    pos_early = _pos_at(3)
    b_early, tok_early = build_maia3_history_tokens(pos_early)
    assert tok_early.shape == (64, 97)
    assert tok_early.dtype == np.float32
    assert np.allclose(tok_early[:, :12], tok_early[:, 12:24])  # padded frames match start board
    assert np.all(tok_early[:, -1] == 0.0)  # clk_ponder dummy column
    assert b_early.turn == chess.BLACK

    # Long prefix (ply=12 >= 8): exact 8-ply sliding window, no identical start padding
    pos_late = _pos_at(12)
    b_late, tok_late = build_maia3_history_tokens(pos_late)
    assert tok_late.shape == (64, 97)
    assert not np.allclose(tok_late[:, :12], tok_late[:, 12:24])
    assert b_late.turn == chess.WHITE

    # Verify calibration table matches real levelrl/maia_calibrate/maia3_79m.json when present
    cal_file = Path("/home/antigravity/Honkware/levelrl/maia_calibrate/maia3_79m.json")
    if cal_file.is_file():
        loaded = load_calibration_table(cal_file)
        assert len(loaded) == len(DEFAULT_MAIA3_79M_CALIBRATION)
        for a, b in zip(loaded, DEFAULT_MAIA3_79M_CALIBRATION):
            assert (a.target, a.dial, a.temp) == (b.target, b.dial, b.temp)

    row_1950 = lookup_calibration(1950)
    assert row_1950.target in (1900, 2000)
    s_raw, o_raw, t_raw = resolve_maia3_elos_and_temp(pos_late, "raw")
    assert (s_raw, o_raw, t_raw) == (2150, 2050, 1.0)
    s_cal, o_cal, t_cal = resolve_maia3_elos_and_temp(pos_late, "calibrated_dial_temp")
    assert s_cal == o_cal  # dial passed for both players
    assert t_cal > 0.0

    # Decode black-to-move logits: verify un-mirroring and [L, D, W] -> (W, D, L) flip
    logits = np.full(4352, -5.0, dtype=np.float32)
    legal_black = next(iter(b_early.legal_moves)).uci()
    logits[moves_dict[mirror_move(legal_black)]] = 3.0
    val_logits = np.array([0.0, 1.0, 2.0], dtype=np.float32)  # [loss, draw, win]
    pred_t1 = decode_maia3_outputs(b_early, logits, val_logits, temperature=1.0, all_moves_dict=moves_dict)
    pred_sharp = decode_maia3_outputs(b_early, logits, val_logits, temperature=0.2, all_moves_dict=moves_dict)
    assert next(iter(pred_t1.move_probs)) == legal_black
    assert pred_sharp.move_probs[legal_black] > pred_t1.move_probs[legal_black]
    assert pred_t1.wdl is not None
    assert pred_t1.wdl[0] > pred_t1.wdl[1] > pred_t1.wdl[2]  # win > draw > loss


def test_temporal_encoding_and_decoding() -> None:
    pos = _pos_at(11, tc_base=180, tc_inc=2)  # black to move
    board, feats = encode_temporal_position(pos)
    assert feats["board_history"].shape == (8, 64)
    assert feats["board_history"].dtype == np.int64
    assert feats["time_history"].shape == (8,)
    assert feats["time_history"].dtype == np.float32
    assert feats["rep_flags"].shape == (8,)
    assert feats["castling"].shape == (4,)
    assert feats["ep_mask"].shape == (64,)
    assert feats["scalars"].shape == (9,)
    assert feats["legal_mask"].shape == (4096,)
    assert feats["legal_mask"].dtype == np.bool_

    # Verify newest-first time history ordering
    th = format_temporal_time_history((1.0, 2.0, 3.5, 4.0))
    assert np.allclose(th, [4.0, 3.5, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    # Verify scalar normalization and raw clock seconds
    assert math.isclose(float(feats["scalars"][0]), (pos.self_elo - 1900.0) / 700.0, abs_tol=1e-5)
    assert math.isclose(float(feats["scalars"][3]), float(pos.self_clock_before), abs_tol=1e-4)
    assert math.isclose(float(feats["scalars"][5]), 2.0, abs_tol=1e-5)
    assert math.isclose(float(feats["scalars"][8]), 180.0, abs_tol=1e-5)

    # Verify collate adds batch axis cleanly
    batch = collate_temporal_batch([feats, feats])
    assert batch["board_history"].shape == (2, 8, 64)
    assert batch["scalars"].shape == (2, 9)

    # Test promotion + 121-bin move-conditional time head decoding
    promo_board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    move_logits = np.zeros(4096, dtype=np.float32)
    a7 = chess.A7
    a8 = chess.A8
    move_logits[a7 * 64 + a8] = 5.0
    promo_logits = np.zeros((8, 4), dtype=np.float32)
    promo_logits[0, 0] = 6.0  # Queen strongly preferred on a-file
    wdl_logits = np.array([-1.0, 0.0, 3.0], dtype=np.float32)  # [loss, draw, win]
    t_base = np.full(NUM_TIME_BINS, -10.0, dtype=np.float32)
    t_base[12] = 10.0  # Peak at 12 seconds
    t_from = np.zeros((64, NUM_TIME_BINS), dtype=np.float32)
    t_to = np.zeros((64, NUM_TIME_BINS), dtype=np.float32)

    assert math.isclose(temporal_move_think_s(t_base, t_from, t_to, a7, a8), 12.0, abs_tol=1e-3)
    pred = decode_temporal_outputs(
        promo_board, move_logits, wdl_logits, 2.0, t_base, t_from, t_to, promo_logits, has_time_head=True
    )
    assert next(iter(pred.move_probs)) == "a7a8q"
    assert pred.move_probs["a7a8q"] > pred.move_probs["a7a8n"]
    assert pred.wdl is not None and pred.wdl[0] > 0.9
    assert pred.resign_prob is not None and math.isclose(pred.resign_prob, 1.0 / (1.0 + math.exp(-2.0)), abs_tol=1e-6)
    assert pred.think_s is not None and math.isclose(pred.think_s, 12.0, abs_tol=1e-2)

    # Test end-to-end TemporalAdapter with fake runner
    def fake_runner(b: dict[str, np.ndarray]):
        bs = b["board_history"].shape[0]
        return (
            np.zeros((bs, 4096), dtype=np.float32),
            np.zeros((bs, 3), dtype=np.float32),
            np.zeros((bs,), dtype=np.float32),
            np.zeros((bs,), dtype=np.float32),
            np.tile(t_base, (bs, 1)),
            np.zeros((bs, 64, NUM_TIME_BINS), dtype=np.float32),
            np.zeros((bs, 64, NUM_TIME_BINS), dtype=np.float32),
            np.zeros((bs, 8, 4), dtype=np.float32),
        )

    adapter = TemporalAdapter(checkpoint="marvin_79m_cond_1650k", runner=fake_runner)
    preds = adapter.predict_batch([pos])
    assert len(preds) == 1
    assert math.isclose(sum(preds[0].move_probs.values()), 1.0, abs_tol=1e-12)
    assert preds[0].think_s is not None and math.isclose(preds[0].think_s, 12.0, abs_tol=1e-2)


def test_otter_preprocessing_and_adapter() -> None:
    assert otter_elo_to_bucket(900) == 0
    assert otter_elo_to_bucket(1100) == 1
    assert otter_elo_to_bucket(1550) == 5
    assert otter_elo_to_bucket(2400) == 10

    assert otter_time_control_to_bucket(30, 0) == 0
    assert otter_time_control_to_bucket(60, 0) == 1
    assert otter_time_control_to_bucket(180, 2) == 2
    assert otter_time_control_to_bucket(600, 0) == 3
    assert otter_time_control_to_bucket(1800, 30) == 4

    assert math.isclose(otter_clock_fraction(90.0, 180), 0.5)
    assert math.isclose(otter_clock_fraction(None, 180), 0.5)
    assert math.isclose(otter_clock_fraction(250.0, 180), 1.0)

    # First two moves: e2e4 (white -> e2e4), c7c5 (black -> mirrored to c2c4)
    canon_hist = otter_canonicalize_history(SAMPLE_MOVES, history_k=OTTER_HISTORY_K)
    assert len(canon_hist) == OTTER_HISTORY_K
    short_hist = otter_canonicalize_history(SAMPLE_MOVES[:2], history_k=OTTER_HISTORY_K)
    assert short_hist == ["e2e4", "c2c4"]

    pos = _pos_at(22, tc_base=600, tc_inc=0)
    inp = prepare_otter_inputs(pos)
    assert inp["time_control"] == "600+0"
    assert inp["tc_bucket"] == 3
    assert len(inp["canonical_history"]) == OTTER_HISTORY_K

    class FakeOtter:
        def predict(self, **kwargs):
            b = chess.Board(kwargs["fen"])
            legal = [m.uci() for m in b.legal_moves]
            return {"moves": [{"move": legal[0], "probability": 0.9}], "win_probability": 0.2}

    adapter = OtterAdapter(model=FakeOtter())
    pred = adapter.predict(pos)
    assert math.isclose(sum(pred.move_probs.values()), 1.0, abs_tol=1e-12)
    assert pred.wdl is None
    assert pred.think_s is None


def test_dsc_and_matilda_preprocessing_and_adapter() -> None:
    pos_b = _pos_at(11, tc_base=600, tc_inc=0, venue="lichess")
    dsc_inp = prepare_dsc_input(pos_b)
    assert len(dsc_inp["board"].move_stack) == 11
    assert (dsc_inp["white_elo"], dsc_inp["black_elo"]) == (2150.0, 2050.0)
    assert dsc_inp["time_control"] == "rapid"
    assert (dsc_inp["rating_system"], dsc_inp["venue"]) == ("lichess", "online")
    assert dsc_time_control("rapid_15_10") == "rapid"
    assert dsc_rating_system_and_venue("otb") == ("fide", "otb")

    mat_board, mat_hist = matilda_history_fens(pos_b)
    assert len(mat_hist) == MATILDA_HISTORY_PLIES
    assert mat_hist[-1] != mat_board.fen()
    # Replay the last move from mat_hist[-1] and verify it reaches mat_board.fen()
    check_b = chess.Board(mat_hist[-1])
    check_b.push_uci(pos_b.moves_prefix[-1])
    assert check_b.fen() == mat_board.fen()

    mat_inp = prepare_matilda_inputs(pos_b)
    assert mat_inp["elo_self"] == pos_b.self_elo
    assert mat_inp["elo_oppo"] == pos_b.opp_elo
    assert mat_inp["tc_base"] == 600.0

    class FakeMatilda:
        def predict(self, board, **kwargs):
            legal = [m.uci() for m in board.legal_moves]

            class _P:
                move_probs = {legal[0]: 0.8, legal[1]: 0.2}
                win_prob = 0.55

            return _P()

    adapter = MatildaAdapter(model=FakeMatilda())
    pred = adapter.predict(pos_b)
    assert math.isclose(sum(pred.move_probs.values()), 1.0, abs_tol=1e-12)
    assert pred.wdl is None


def test_colab_helpers_parquet_and_pgn_export(tmp_path: Path) -> None:
    assert parse_install_hint("pip install 'torch>=2.5' python-chess") == ["torch>=2.5", "python-chess"]

    pos = _pos_at(10)
    board = board_from_position(pos)
    raw = {pos.target_move: 0.4}
    for m in board.legal_moves:
        raw.setdefault(m.uci(), 0.01)
    pred = Prediction(
        move_probs=normalize_legal_probs(board, raw),
        wdl=(0.5, 0.3, 0.2),
        think_s=3.5,
        resign_prob=0.02,
    )
    row = prediction_to_row(pos, pred)
    assert row["top1_move"] == pos.target_move
    assert row["target_rank"] == 1
    assert row["hpd_mass"] == 0.0
    assert len(row["top5_moves"]) == 5
    assert row["wdl_win"] == 0.5

    out_pq = tmp_path / "preds.parquet"
    n = write_predictions_parquet([pos], [pred], out_pq)
    assert n == 1
    table = pq.read_table(out_pq)
    assert table.num_rows == 1
    assert table.column("top1_move")[0].as_py() == pos.target_move

    g_res = GauntletGameResult(
        game_id="blitz_3_2_elo_1900_0",
        rung="elo_1900",
        rung_elo=1900.0,
        tc_name="blitz_3_2",
        model_color="white",
        model_score=1.0,
        result="1-0",
        termination="normal",
        plies=4,
        model_clock_final=178.0,
        opp_clock_final=177.0,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
        clocks_after=(180.0, 180.0, 178.0, 177.0),
        think_times=(0.0, 0.0, 4.0, 5.0),
    )
    pgn_text = gauntlet_result_to_pgn(
        g_res,
        model_name="maia3_79m",
        model_elo=1800,
        tc=TimeControl("blitz_3_2", 180, 2),
    )
    parsed = chess.pgn.read_game(io.StringIO(pgn_text))
    assert parsed is not None
    assert parsed.headers["White"] == "maia3_79m"
    assert parsed.headers["Black"] == "Stockfish19_elo_1900"
    assert parsed.headers["TimeControl"] == "180+2"
    mainline = list(parsed.mainline())
    assert [n.move.uci() for n in mainline] == ["e2e4", "e7e5", "g1f3", "b8c6"]
    assert "[%clk 0:02:58.00]" in mainline[2].comment
