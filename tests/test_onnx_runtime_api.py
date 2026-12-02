from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from ponder.eval.adapters.base import BaseAdapter
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.export import OnnxSys2Reranker
from ponder.models.sys2.features import CAND_FEAT_DIM, CTX_FEAT_DIM, MAX_CANDIDATES
from ponder.models.sys2.reranker import PonderSys2Reranker, Sys2RerankerConfig
from ponder.schema import EvalPosition, Prediction


class _StubSys1Adapter(BaseAdapter):
    name = "stub_sys1"

    def predict(self, pos: EvalPosition) -> Prediction:
        board = chess.Board(pos.fen)
        moves = [m.uci() for m in board.legal_moves]
        p = 1.0 / len(moves)
        return Prediction(
            move_probs={m: p for m in moves},
            wdl=(0.45, 0.25, 0.30),
            think_s=4.5,
            resign_prob=0.01,
        )


def test_eval_position_from_fen_and_moves_prefix() -> None:
    moves = ("e2e4", "c7c5", "g1f3", "d7d6")
    pos = EvalPosition.from_fen(
        moves_prefix=moves,
        clocks_prefix=(600.0, 600.0, 597.0, 595.0),
        think_prefix=(0.0, 0.0, 3.0, 5.0),
        self_elo=1850,
        opp_elo=1900,
        tc_base=600,
        tc_inc=0,
        self_clock_before=597.0,
        opp_clock_before=595.0,
    )
    pos.validate()
    assert pos.ply == 4
    assert pos.speed == "rapid_10_0"
    assert pos.clock_band == "comfortable"
    assert pos.under_30s is False
    assert pos.phase == "opening"

    fen_pos = EvalPosition.from_fen(chess.STARTING_FEN, self_elo=1500, tc_base=180, tc_inc=2, self_clock_before=15.0)
    assert fen_pos.speed == "blitz"
    assert fen_pos.under_30s is True


def test_onnx_sys2_reranker_matches_pytorch_and_runs_in_wrapper(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    cfg = Sys2RerankerConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0)
    torch.manual_seed(0)
    pt_model = PonderSys2Reranker(cfg).eval()
    onnx_path = pt_model.export_onnx(tmp_path / "sys2_tiny.onnx")
    ort_model = OnnxSys2Reranker(onnx_path)

    rng = np.random.default_rng(7)
    cand_feats = rng.standard_normal((1, MAX_CANDIDATES, CAND_FEAT_DIM)).astype(np.float32)
    cand_mask = np.zeros((1, MAX_CANDIDATES), dtype=np.bool_)
    cand_mask[0, :6] = True
    prior_probs = np.zeros((1, MAX_CANDIDATES), dtype=np.float32)
    prior_probs[0, :6] = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04], dtype=np.float32)
    ctx_feats = rng.standard_normal((1, CTX_FEAT_DIM)).astype(np.float32)
    prior_wdl = np.array([[0.45, 0.25, 0.30]], dtype=np.float32)

    with torch.no_grad():
        pt_out = pt_model(
            torch.from_numpy(cand_feats),
            torch.from_numpy(cand_mask),
            torch.from_numpy(prior_probs),
            torch.from_numpy(ctx_feats),
            prior_wdl=torch.from_numpy(prior_wdl),
        )
    ort_out = ort_model.run_numpy(cand_feats, cand_mask, prior_probs, ctx_feats, prior_wdl=prior_wdl)

    assert np.allclose(ort_out.probs, pt_out.probs.numpy(), atol=1e-5)
    assert np.allclose(ort_out.wdl_probs, pt_out.wdl_probs.numpy(), atol=1e-5)
    assert np.allclose(ort_out.log_scale, pt_out.log_scale.numpy(), atol=1e-5)

    pos = EvalPosition.from_fen(moves_prefix=("e2e4", "e7e5"), self_elo=1800, tc_base=300, tc_inc=2)
    wrapper_pt = Sys2RerankedAdapter(_StubSys1Adapter(), pt_model, stockfish_path=None, keep_horizons=(False, False, False, False))
    wrapper_ort = Sys2RerankedAdapter(_StubSys1Adapter(), ort_model, stockfish_path=None, keep_horizons=(False, False, False, False))
    pred_pt = wrapper_pt.predict(pos)
    pred_ort = wrapper_ort.predict(pos)

    assert set(pred_pt.move_probs) == set(pred_ort.move_probs)
    max_diff = max(abs(pred_pt.move_probs[m] - pred_ort.move_probs[m]) for m in pred_pt.move_probs)
    assert max_diff < 1e-5
