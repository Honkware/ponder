from __future__ import annotations

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.models.sys2.reranker import PonderSys2Reranker
from ponder.schema import EvalPosition, Prediction


class _StubAdapter(BaseAdapter):
    name = "stub_sys1"

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        out: list[Prediction] = []
        for pos in positions:
            board = chess.Board(pos.fen)
            moves = [m.uci() for m in board.legal_moves]
            weights = np.linspace(float(len(moves)), 1.0, num=len(moves))
            probs = weights / weights.sum()
            out.append(
                Prediction(
                    move_probs={m: float(p) for m, p in zip(moves, probs, strict=True)},
                    wdl=(0.45, 0.25, 0.30),
                    think_s=120.0,
                    resign_prob=0.01,
                )
            )
        return out


def test_sys2_wrapper_zero_init_identity_and_clock_bound() -> None:
    pos = EvalPosition(
        game_id="g1",
        month="2026-09",
        ply=10,
        fen=chess.STARTING_FEN,
        moves_prefix=(),
        clocks_prefix=(),
        think_prefix=(),
        target_move="e2e4",
        target_think_s=2.0,
        target_resign=False,
        mover_outcome=1,
        self_elo=1800,
        opp_elo=1800,
        tc_base=600,
        tc_inc=0,
        self_clock_before=20.0,
        opp_clock_before=30.0,
        speed="rapid_10_0",
        clock_band="critical",
        think_band="2_4s",
        under_30s=True,
        phase="opening",
    )
    base = _StubAdapter()
    base_pred = base.predict(pos)
    reranker = PonderSys2Reranker()
    wrapped = Sys2RerankedAdapter(
        base,
        reranker,
        stockfish_path=None,
        keep_horizons=(False, False, False, False),
        device="cpu",
    )
    sys2_pred = wrapped.predict(pos)

    for m, p in base_pred.move_probs.items():
        assert abs(sys2_pred.move_probs[m] - p) < 1e-5
    assert sys2_pred.wdl is not None and base_pred.wdl is not None
    assert np.allclose(sys2_pred.wdl, base_pred.wdl, atol=1e-4)
    # No-increment 20s remaining clock must bound the huge 120s base think_s strictly below 0.35 * 20s.
    assert sys2_pred.think_s is not None
    assert sys2_pred.think_s <= 0.35 * 20.0 + 1e-6


def test_sys2_wrapper_with_stockfish19_and_hpd() -> None:
    from pathlib import Path
    import pytest
    from ponder.models.sys2.hpd_proj import HpdInfoProjector

    sf_path = Path.home() / ".cache/ponder/stockfish19/stockfish"
    if not sf_path.is_file():
        pytest.skip("local Stockfish 19 binary not available")

    pos = EvalPosition(
        game_id="g2",
        month="2026-09",
        ply=12,
        fen=chess.STARTING_FEN,
        moves_prefix=(),
        clocks_prefix=(),
        think_prefix=(),
        target_move="e2e4",
        target_think_s=4.0,
        target_resign=False,
        mover_outcome=1,
        self_elo=1800,
        opp_elo=1800,
        tc_base=600,
        tc_inc=0,
        self_clock_before=120.0,
        opp_clock_before=120.0,
        speed="rapid_10_0",
        clock_band="moderate",
        think_band="4_7s",
        under_30s=False,
        phase="opening",
    )
    wrapped = Sys2RerankedAdapter(
        _StubAdapter(),
        PonderSys2Reranker(),
        stockfish_path=sf_path,
        keep_horizons=(True, True, True, False),
        hpd_projector=HpdInfoProjector(),
        device="cpu",
    )
    try:
        out = wrapped.predict(pos)
    finally:
        wrapped.close()
    assert abs(sum(out.move_probs.values()) - 1.0) < 1e-6
    assert out.think_s is not None and out.think_s <= 0.35 * 120.0 + 1e-6
