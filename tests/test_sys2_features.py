from __future__ import annotations

import math
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ponder.eval.forensics import MOVE_CLASSES, CandidateEval
from ponder.models.sys2.features import (
    CAND_FEAT_DIM,
    CTX_FEAT_DIM,
    HORIZONS,
    MAX_CANDIDATES,
    PHASES,
    SPEEDS,
    MultiHorizonStockfish,
    apply_horizon_mask,
    extract_candidate_features,
)
from ponder.schema import (
    EvalPosition,
    GameRecord,
    Prediction,
    extract_position,
    write_positions_parquet,
)
from ponder.train.annotate_sys2 import (
    annotate_sys2_dataset,
    load_sys2_dataset,
    main as annotate_main,
    parse_horizons,
    write_sys2_parquet,
)

STOCKFISH_PATH = Path("/home/antigravity/.cache/ponder/stockfish19/stockfish")


def _make_position(
    fen: str,
    *,
    game_id: str = "g1",
    ply: int = 12,
    target_move: str = "",
    target_resign: bool = False,
    self_elo: int = 1900,
    opp_elo: int = 1700,
    tc_base: int = 600,
    tc_inc: int = 0,
    self_clock_before: float | None = 300.0,
    opp_clock_before: float | None = 450.0,
    speed: str = "rapid_10_0",
    phase: str = "opening",
    under_30s: bool | None = False,
    target_think_s: float | None = 3.5,
    mover_outcome: int = 1,
) -> EvalPosition:
    return EvalPosition(
        game_id=game_id,
        month="2026-09",
        ply=ply,
        fen=fen,
        moves_prefix=(),
        clocks_prefix=(),
        think_prefix=(),
        target_move=target_move,
        target_think_s=target_think_s,
        target_resign=target_resign,
        mover_outcome=mover_outcome,
        self_elo=self_elo,
        opp_elo=opp_elo,
        tc_base=tc_base,
        tc_inc=tc_inc,
        self_clock_before=self_clock_before,
        opp_clock_before=opp_clock_before,
        speed=speed,
        clock_band="moderate" if self_clock_before is not None else None,
        think_band="2_4s" if target_think_s is not None else None,
        under_30s=under_30s,
        phase=phase,
    )


def _write_preds_parquet(
    rows: list[tuple[str, int, Prediction]],
    path: Path,
) -> None:
    payload = []
    for gid, ply, pred in rows:
        ranked = sorted(pred.move_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        w = None if pred.wdl is None else float(pred.wdl[0])
        d = None if pred.wdl is None else float(pred.wdl[1])
        l = None if pred.wdl is None else float(pred.wdl[2])
        payload.append(
            {
                "game_id": gid,
                "ply": ply,
                "legal_moves": [m for m, _ in ranked],
                "legal_probs": [float(p) for _, p in ranked],
                "wdl_win": w,
                "wdl_draw": d,
                "wdl_loss": l,
                "think_s": pred.think_s,
                "resign_prob": pred.resign_prob,
            }
        )
    schema = pa.schema(
        [
            ("game_id", pa.string()),
            ("ply", pa.int32()),
            ("legal_moves", pa.list_(pa.string())),
            ("legal_probs", pa.list_(pa.float32())),
            ("wdl_win", pa.float32()),
            ("wdl_draw", pa.float32()),
            ("wdl_loss", pa.float32()),
            ("think_s", pa.float32()),
            ("resign_prob", pa.float32()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(payload, schema=schema), path)


def test_contract_constants() -> None:
    assert MAX_CANDIDATES == 16
    assert HORIZONS == (160, 1600, 16000, 60000)
    assert CAND_FEAT_DIM == 36
    assert CTX_FEAT_DIM == 32
    assert PHASES == ("opening", "middlegame", "endgame")
    assert SPEEDS == ("bullet", "blitz", "rapid_10_0", "rapid_15_10", "rapid_other", "classical")


def test_prior_and_context_features_exact_values() -> None:
    pos = _make_position(
        chess.STARTING_FEN,
        ply=12,
        target_move="d2d4",
        self_elo=1900,
        opp_elo=1700,
        tc_base=600,
        tc_inc=5,
        self_clock_before=300.0,
        opp_clock_before=450.0,
        speed="rapid_other",
        phase="opening",
        under_30s=False,
    )
    pred = Prediction(
        move_probs={"e2e4": 0.65, "d2d4": 0.349999, "g1f3": 1e-6},
        wdl=(0.50, 0.30, 0.20),
        think_s=3.0,
    )

    ex = extract_candidate_features(pos, pred, sf_horizon_evals=None, max_candidates=16)

    assert ex.candidate_moves == ("e2e4", "d2d4", "g1f3")
    assert ex.cand_mask.shape == (16,)
    assert ex.cand_mask.dtype == np.bool_
    assert ex.cand_mask[:3].all()
    assert not ex.cand_mask[3:].any()
    assert ex.cand_feats.shape == (16, 36)
    assert ex.cand_feats.dtype == np.float32
    assert ex.ctx_feats.shape == (32,)
    assert ex.ctx_feats.dtype == np.float32
    assert ex.target_idx == 1
    assert ex.move_classes is None
    assert ex.cpls is None
    assert ex.blunder_types is None

    # Padded rows must be identically zero.
    assert np.all(ex.cand_feats[3:] == 0.0)
    assert np.all(ex.prior_probs[3:] == 0.0)
    # Zero search nodes -> horizon and delta slices are zero.
    assert np.all(ex.cand_feats[:, 16:36] == 0.0)

    p0, p1, p2 = 0.65, 0.349999, 1e-6
    assert math.isclose(float(ex.cand_feats[0, 0]), math.log(p0), rel_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[2, 0]), -12.0, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[0, 1]), p0, rel_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[0, 2]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[1, 2]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[2, 2]), 1.0, abs_tol=1e-6)
    assert float(ex.cand_feats[0, 3]) == 1.0
    assert float(ex.cand_feats[1, 3]) == 0.0
    assert math.isclose(float(ex.cand_feats[1, 4]), p1 - p0, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[0, 5]), p0 - p1, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[2, 5]), p2, abs_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[1, 6]), p0 + p1, rel_tol=1e-6)
    assert math.isclose(float(ex.cand_feats[0, 7]), math.log1p(20) / 4.0, rel_tol=1e-6)

    # Context vector checks.
    assert math.isclose(float(ex.ctx_feats[0]), (1900 - 1600) / 600.0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[1]), (1700 - 1600) / 600.0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[2]), (1900 - 1700) / 400.0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[3]), math.log1p(600) / 8.0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[4]), math.log1p(5) / 4.0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[5]), 0.5, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[6]), 0.75, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[7]), math.log1p(300.0) / 8.0, rel_tol=1e-6)
    assert float(ex.ctx_feats[8]) == 0.0
    assert math.isclose(float(ex.ctx_feats[9]), 12.0 / 120.0, rel_tol=1e-6)
    assert list(ex.ctx_feats[10:13]) == [1.0, 0.0, 0.0]
    assert list(ex.ctx_feats[13:19]) == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    expected_ent = -(p0 * math.log(p0) + p1 * math.log(p1) + p2 * math.log(p2))
    assert math.isclose(float(ex.ctx_feats[19]), expected_ent / 3.0, rel_tol=1e-5)
    assert math.isclose(float(ex.ctx_feats[20]), p0, rel_tol=1e-6)
    assert math.isclose(float(ex.ctx_feats[21]), p0 - p1, rel_tol=1e-6)
    assert np.allclose(ex.ctx_feats[22:25], [0.50, 0.30, 0.20], atol=1e-6)
    assert math.isclose(float(ex.ctx_feats[25]), math.log1p(3.0) / 4.0, rel_tol=1e-6)
    assert float(ex.ctx_feats[26]) == 1.0
    assert float(ex.ctx_feats[27]) == 1.0
    assert list(ex.ctx_feats[28:32]) == [0.0, 0.0, 0.0, 0.0]


def test_context_defaults_forced_move_and_target_idx_edge_cases() -> None:
    # Single legal move: Kh1->g1 (black rook checks on h8, black king on g3 covers g2/h2).
    fen = "7r/8/8/8/8/6k1/8/7K w - - 0 1"
    board = chess.Board(fen)
    legal = [mv.uci() for mv in board.legal_moves]
    assert legal == ["h1g1"]

    pos = _make_position(
        fen,
        ply=180,
        target_move="h1g1",
        self_clock_before=None,
        opp_clock_before=None,
        under_30s=None,
        phase="endgame",
        speed="classical",
    )
    pred = Prediction(move_probs={"h1g1": 1.0}, wdl=None, think_s=None)
    ex = extract_candidate_features(pos, pred)

    assert ex.candidate_moves == ("h1g1",)
    assert ex.target_idx == 0
    assert float(ex.cand_feats[0, 2]) == 0.0  # rank_norm when K=1
    assert float(ex.ctx_feats[5]) == 0.5
    assert float(ex.ctx_feats[6]) == 0.5
    assert float(ex.ctx_feats[7]) == 0.5
    assert float(ex.ctx_feats[8]) == 0.0
    assert float(ex.ctx_feats[9]) == 1.0  # ply clamped at 120
    assert list(ex.ctx_feats[10:13]) == [0.0, 0.0, 1.0]
    assert list(ex.ctx_feats[13:19]) == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert np.allclose(ex.ctx_feats[22:25], [0.33, 0.34, 0.33], atol=1e-6)
    assert float(ex.ctx_feats[25]) == 0.0
    assert float(ex.ctx_feats[26]) == 0.0
    assert float(ex.ctx_feats[27]) == 0.0

    # Target outside top-K -> target_idx == -1.
    start_pos = _make_position(chess.STARTING_FEN, target_move="h2h3")
    start_pred = Prediction(move_probs={"e2e4": 0.6, "d2d4": 0.3, "h2h3": 0.1})
    ex_outside = extract_candidate_features(start_pos, start_pred, max_candidates=2)
    assert ex_outside.candidate_moves == ("e2e4", "d2d4")
    assert ex_outside.target_idx == -1

    # Resignation -> target_idx == -1 even if move_probs present.
    resign_pos = _make_position(chess.STARTING_FEN, target_move="", target_resign=True)
    ex_resign = extract_candidate_features(resign_pos, start_pred)
    assert ex_resign.target_idx == -1


def test_tactical_features_capture_ep_check_promo_castle_and_attack_defense() -> None:
    fen = "4k3/P1p5/8/3pP3/3r4/8/3Q4/R3K2R w KQ d6 0 1"
    board = chess.Board(fen)
    moves = ["e1g1", "e5d6", "a7a8q", "d2d4", "d2a5"]
    for u in moves:
        assert chess.Move.from_uci(u) in board.legal_moves

    pos = _make_position(fen, target_move="a7a8q", phase="middlegame", speed="blitz")
    pred = Prediction(
        move_probs={"e1g1": 0.30, "e5d6": 0.25, "a7a8q": 0.20, "d2d4": 0.15, "d2a5": 0.10}
    )
    ex = extract_candidate_features(pos, pred)

    # 0: e1g1 (castle, king moved, g1 not attacked, rook lands on f1 and defends g1).
    f_castle = ex.cand_feats[0, 8:16]
    assert list(f_castle[:5]) == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert float(f_castle[5]) == 0.0
    assert float(f_castle[6]) == 0.0
    assert float(f_castle[7]) == 1.0

    # 1: e5d6 (en passant capture, pawn takes pawn, d6 attacked by c7 pawn, undefended by white).
    f_ep = ex.cand_feats[1, 8:16]
    assert list(f_ep[:4]) == [1.0, 0.0, 0.0, 0.0]
    assert math.isclose(float(f_ep[4]), 1.0 / 9.0, rel_tol=1e-6)
    assert math.isclose(float(f_ep[5]), 1.0 / 9.0, rel_tol=1e-6)
    assert float(f_ep[6]) == 1.0
    assert float(f_ep[7]) == 0.0

    # 2: a7a8q (promotion + check on e8, not capture).
    f_promo = ex.cand_feats[2, 8:16]
    assert list(f_promo[:4]) == [0.0, 1.0, 1.0, 0.0]
    assert math.isclose(float(f_promo[4]), 1.0 / 9.0, rel_tol=1e-6)
    assert float(f_promo[5]) == 0.0

    # 3: d2d4 (queen captures rook, d4 undefended by white, not attacked by black).
    f_cap = ex.cand_feats[3, 8:16]
    assert list(f_cap[:4]) == [1.0, 0.0, 0.0, 0.0]
    assert math.isclose(float(f_cap[4]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(f_cap[5]), 5.0 / 9.0, rel_tol=1e-6)
    assert float(f_cap[6]) == 0.0
    assert float(f_cap[7]) == 0.0


def test_horizon_features_deltas_blunder_types_and_mask_invariance() -> None:
    # After 1. e4 e5 2. Bc4 Nf6: Qd1-h5 drops the queen to Nf6xh5 (piece_drop).
    fen = "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3"
    pos = _make_position(fen, target_move="d2d3", phase="opening", speed="rapid_10_0")
    pred = Prediction(
        move_probs={"d2d3": 0.45, "b1c3": 0.35, "d1h5": 0.20},
        wdl=(0.45, 0.30, 0.25),
        think_s=2.5,
    )

    # Best move flips twice: h0=b1c3 -> h1=d2d3 -> h2=d2d3 -> h3=b1c3 (2 flips -> 2/3).
    # At deepest horizon h3, d1h5 is a blunder with PV reply f6h5 (knight captures queen -> piece_drop).
    sf_evals = {
        160: [
            CandidateEval("b1c3", cp=30, mate=None, wdl_expected=0.55, pv=("b1c3", "f8c5")),
            CandidateEval("d2d3", cp=20, mate=None, wdl_expected=0.52, pv=("d2d3", "f8c5")),
            CandidateEval("d1h5", cp=-100, mate=None, wdl_expected=0.40, pv=("d1h5", "f6h5")),
        ],
        1600: [
            CandidateEval("d2d3", cp=50, mate=None, wdl_expected=0.58, pv=("d2d3", "f8c5")),
            CandidateEval("b1c3", cp=25, mate=None, wdl_expected=0.54, pv=("b1c3", "f8c5")),
            CandidateEval("d1h5", cp=-700, mate=None, wdl_expected=0.08, pv=("d1h5", "f6h5")),
        ],
        16000: [
            CandidateEval("d2d3", cp=60, mate=None, wdl_expected=0.60, pv=("d2d3", "f8c5")),
            CandidateEval("b1c3", cp=40, mate=None, wdl_expected=0.57, pv=("b1c3", "f8c5")),
            CandidateEval("d1h5", cp=None, mate=-4, wdl_expected=0.00, pv=("d1h5", "f6h5")),
        ],
        60000: [
            CandidateEval("b1c3", cp=70, mate=None, wdl_expected=0.62, pv=("b1c3", "f8c5")),
            CandidateEval("d2d3", cp=55, mate=None, wdl_expected=0.59, pv=("d2d3", "f8c5")),
            CandidateEval("d1h5", cp=None, mate=-3, wdl_expected=0.00, pv=("d1h5", "f6h5")),
        ],
    }

    ex_all = extract_candidate_features(pos, pred, sf_horizon_evals=sf_evals)
    assert list(ex_all.ctx_feats[28:32]) == [1.0, 1.0, 1.0, 1.0]
    assert ex_all.candidate_moves == ("d2d3", "b1c3", "d1h5")

    # Candidate 0 = d2d3: wp across horizons = [0.52, 0.58, 0.60, 0.59].
    assert math.isclose(float(ex_all.cand_feats[0, 16]), 0.52, abs_tol=1e-6)
    assert math.isclose(float(ex_all.cand_feats[0, 17]), 0.03, abs_tol=1e-6)  # 0.55 - 0.52
    assert math.isclose(float(ex_all.cand_feats[0, 18]), 10.0 / 500.0, abs_tol=1e-6)
    assert float(ex_all.cand_feats[0, 19]) == 0.0
    assert float(ex_all.cand_feats[0, 23]) == 1.0  # best at h1
    assert float(ex_all.cand_feats[0, 27]) == 1.0  # best at h2
    assert float(ex_all.cand_feats[0, 31]) == 0.0  # not best at h3

    # Mate cp_drop is clipped at 1000 / 500 = 2.0 on candidate 2 (d1h5) at h2 and h3.
    assert math.isclose(float(ex_all.cand_feats[2, 26]), 2.0, abs_tol=1e-6)
    assert math.isclose(float(ex_all.cand_feats[2, 30]), 2.0, abs_tol=1e-6)

    # Deltas for candidate 0 (d2d3): [0.06, 0.02, -0.01, 2/3].
    assert math.isclose(float(ex_all.cand_feats[0, 32]), 0.06, abs_tol=1e-6)
    assert math.isclose(float(ex_all.cand_feats[0, 33]), 0.02, abs_tol=1e-6)
    assert math.isclose(float(ex_all.cand_feats[0, 34]), -0.01, abs_tol=1e-6)
    assert math.isclose(float(ex_all.cand_feats[0, 35]), 2.0 / 3.0, abs_tol=1e-6)
    # Padded rows keep delta[35] == 0.0.
    assert float(ex_all.cand_feats[3, 35]) == 0.0

    # Deepest horizon classifications and blunder type.
    assert ex_all.move_classes is not None
    assert len(ex_all.move_classes) == MAX_CANDIDATES
    assert ex_all.move_classes[1] == "best"  # b1c3
    assert ex_all.move_classes[2] == "blunder"  # d1h5
    assert ex_all.move_classes[3] == ""
    assert ex_all.blunder_types is not None
    assert ex_all.blunder_types[2] == "piece_drop"
    assert ex_all.blunder_types[0] == ""
    assert ex_all.cpls is not None
    assert ex_all.cpls.shape == (MAX_CANDIDATES,)
    assert float(ex_all.cpls[1]) == 0.0
    assert float(ex_all.cpls[2]) == 1070.0  # 70 - (-1000)

    # Exact invariance: apply_horizon_mask(all_4, keep) == extract_candidate_features(filtered).
    orig_cf = ex_all.cand_feats.copy()
    orig_xf = ex_all.ctx_feats.copy()
    subsets = [
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
        (False, True, True, True),
        (True, True, True, True),
    ]
    for keep in subsets:
        masked_cf, masked_xf = apply_horizon_mask(ex_all.cand_feats, ex_all.ctx_feats, keep)
        filtered = {h: sf_evals[h] for h, flag in zip(HORIZONS, keep, strict=True) if flag}
        ex_sub = extract_candidate_features(pos, pred, sf_horizon_evals=filtered or None)
        assert np.allclose(masked_cf, ex_sub.cand_feats, atol=1e-6), f"cand mismatch for {keep}"
        assert np.allclose(masked_xf, ex_sub.ctx_feats, atol=1e-6), f"ctx mismatch for {keep}"

    # Input arrays must not be mutated by apply_horizon_mask.
    assert np.array_equal(ex_all.cand_feats, orig_cf)
    assert np.array_equal(ex_all.ctx_feats, orig_xf)

    # Batched apply_horizon_mask matches single-example masking and respects unavailable horizons.
    ex_two = extract_candidate_features(
        pos, pred, sf_horizon_evals={160: sf_evals[160], 1600: sf_evals[1600]}
    )
    batch_cf = np.stack([ex_all.cand_feats, ex_two.cand_feats], axis=0)
    batch_xf = np.stack([ex_all.ctx_feats, ex_two.ctx_feats], axis=0)
    b_cf, b_xf = apply_horizon_mask(batch_cf, batch_xf, (True, False, True, True))
    s0_cf, s0_xf = apply_horizon_mask(ex_all.cand_feats, ex_all.ctx_feats, (True, False, True, True))
    s1_cf, s1_xf = apply_horizon_mask(ex_two.cand_feats, ex_two.ctx_feats, (True, False, True, True))
    assert np.allclose(b_cf[0], s0_cf, atol=1e-6)
    assert np.allclose(b_xf[0], s0_xf, atol=1e-6)
    assert np.allclose(b_cf[1], s1_cf, atol=1e-6)
    assert np.allclose(b_xf[1], s1_xf, atol=1e-6)
    # Row 1 did not have h2/h3 originally, so they must remain 0.0.
    assert list(b_xf[1, 28:32]) == [1.0, 0.0, 0.0, 0.0]


def test_parquet_roundtrip_and_zero_node_cli_with_players(tmp_path: Path) -> None:
    game = GameRecord(
        game_id="game_rt",
        month="2026-09",
        white="alice_gm",
        black="bob_im",
        white_elo=2450,
        black_elo=2410,
        tc_base=600,
        tc_inc=0,
        result="1-0",
        termination="normal",
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
        clocks_after=(600.0, 600.0, 594.0, 591.0),
    )
    p0 = extract_position(game, ply=0)
    p2 = extract_position(game, ply=2)

    # Write eval parquet with optional white_player / black_player columns.
    eval_pq = tmp_path / "eval_with_players.parquet"
    write_positions_parquet([p0, p2], eval_pq)
    tbl = pq.read_table(eval_pq)
    tbl = tbl.append_column("white_player", pa.array(["alice_gm", "alice_gm"], type=pa.string()))
    tbl = tbl.append_column("black_player", pa.array(["bob_im", "bob_im"], type=pa.string()))
    pq.write_table(tbl, eval_pq)

    preds_pq = tmp_path / "preds.parquet"
    pred0 = Prediction(move_probs={"e2e4": 0.55, "d2d4": 0.45}, wdl=(0.4, 0.3, 0.3), think_s=1.2)
    pred2 = Prediction(move_probs={"g1f3": 0.70, "f1c4": 0.30}, wdl=(0.45, 0.35, 0.20), think_s=4.0)
    _write_preds_parquet([("game_rt", 0, pred0), ("game_rt", 2, pred2)], preds_pq)

    out_1 = tmp_path / "sys2_w1.parquet"
    out_2 = tmp_path / "sys2_w2.parquet"
    rc = annotate_main(
        [
            "--eval-parquet",
            str(eval_pq),
            "--preds-parquet",
            str(preds_pq),
            "--out-parquet",
            str(out_1),
            "--horizons",
            "none",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    written_2 = annotate_sys2_dataset(
        eval_pq,
        preds_pq,
        out_2,
        horizons=(),
        workers=2,
    )
    assert written_2 == 2

    ds1 = load_sys2_dataset(out_1)
    ds2 = load_sys2_dataset(out_2)
    assert len(ds1) == 2
    assert ds1.cand_feats.shape == (2, MAX_CANDIDATES, CAND_FEAT_DIM)
    assert ds1.ctx_feats.shape == (2, CTX_FEAT_DIM)
    assert ds1.game_ids == ["game_rt", "game_rt"]
    assert list(ds1.plies) == [0, 2]
    assert ds1.white_players == ["alice_gm", "alice_gm"]
    assert ds1.black_players == ["bob_im", "bob_im"]
    assert list(ds1.target_idx) == [0, 0]
    assert list(ds1.target_wdl_outcome) == [1, 1]
    assert np.allclose(ds1.cand_feats, ds2.cand_feats)
    assert np.allclose(ds1.ctx_feats, ds2.ctx_feats)
    assert ds1.metadata[0]["white_player"] == "alice_gm"
    assert ds1[0].move_classes is None
    assert ds1[0].cpls is None

    # Test build_sys2_row + write_sys2_parquet + load_sys2_dataset with empty table.
    empty_pq = tmp_path / "empty.parquet"
    assert write_sys2_parquet([], empty_pq) == 0
    ds_empty = load_sys2_dataset(empty_pq)
    assert len(ds_empty) == 0
    assert ds_empty.cand_feats.shape == (0, MAX_CANDIDATES, CAND_FEAT_DIM)

    assert parse_horizons("none") == ()
    assert parse_horizons("160, 1600, 16000, 60000") == HORIZONS
    with pytest.raises(ValueError):
        parse_horizons("1600,160")


@pytest.mark.skipif(not STOCKFISH_PATH.exists(), reason="Stockfish 19 binary not installed")
def test_multi_horizon_stockfish19_real_integration(tmp_path: Path) -> None:
    # After 1. e4 e5 2. Bc4 Nf6: Qd1-h5 drops the queen to Nf6xh5 (piece_drop).
    fen = "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3"
    board = chess.Board(fen)
    cands = ["d2d3", "b1c3", "g1f3", "d2d4", "d1h5"]

    with MultiHorizonStockfish(STOCKFISH_PATH, horizons=HORIZONS, threads=1, hash_mb=16) as sf:
        res = sf.evaluate(board, cands)

    assert set(res.horizon_evals.keys()) == set(HORIZONS)
    for h in HORIZONS:
        evals = res.horizon_evals[h]
        assert {c.move_uci for c in evals} == set(cands)
        for c in evals:
            assert 0.0 <= c.wdl_expected <= 1.0

    assert set(res.annotations.keys()) == set(cands)
    for ann in res.annotations.values():
        assert ann.move_class in MOVE_CLASSES
    assert res.annotations["d1h5"].move_class == "blunder"
    assert res.blunder_types.get("d1h5") == "piece_drop"

    pos = _make_position(fen, target_move="d2d3", phase="opening", speed="rapid_10_0")
    pred = Prediction(
        move_probs={"d2d3": 0.35, "b1c3": 0.25, "g1f3": 0.20, "d2d4": 0.15, "d1h5": 0.05},
        wdl=(0.40, 0.35, 0.25),
        think_s=2.0,
    )
    ex = extract_candidate_features(pos, pred, sf_horizon_evals=res)
    assert np.all(np.isfinite(ex.cand_feats))
    assert np.all(np.isfinite(ex.ctx_feats))
    assert list(ex.ctx_feats[28:32]) == [1.0, 1.0, 1.0, 1.0]
    assert ex.move_classes is not None
    assert ex.move_classes[4] == "blunder"
    assert ex.blunder_types is not None
    assert ex.blunder_types[4] == "piece_drop"

    # End-to-end Parquet write + reload via annotate_sys2_dataset with Stockfish 19.
    eval_pq = tmp_path / "sf_eval.parquet"
    preds_pq = tmp_path / "sf_preds.parquet"
    out_pq = tmp_path / "sf_sys2.parquet"
    write_positions_parquet([pos], eval_pq)
    _write_preds_parquet([(pos.game_id, pos.ply, pred)], preds_pq)

    n_written = annotate_sys2_dataset(
        eval_pq,
        preds_pq,
        out_pq,
        stockfish=STOCKFISH_PATH,
        workers=1,
        horizons=(160, 1600),
        limit=1,
    )
    assert n_written == 1
    ds = load_sys2_dataset(out_pq)
    assert len(ds) == 1
    assert list(ds.ctx_feats[0, 28:32]) == [1.0, 1.0, 0.0, 0.0]
    assert ds[0].move_classes is not None
    assert ds[0].move_classes[4] == "blunder"
    assert ds[0].blunder_types is not None
    assert ds[0].blunder_types[4] == "piece_drop"
    assert np.all(np.isfinite(ds.cand_feats))
    assert np.all(np.isfinite(ds.ctx_feats))
