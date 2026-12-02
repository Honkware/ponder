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


def test_sys2_wrapper_elo_tactical_filter_scales_with_elo_and_clock() -> None:
    from ponder.models.sys2.features import CandidateEval, MultiHorizonResult, classify_candidates

    # White to move with multiple legal moves; stub prior favors a2a3 (blunder) over e2e4 (sound).
    class _BlunderBiasAdapter(BaseAdapter):
        name = "stub_blunder"

        def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
            out: list[Prediction] = []
            for pos in positions:
                board = chess.Board(pos.fen)
                moves = [m.uci() for m in board.legal_moves]
                probs = {m: 0.01 for m in moves}
                probs["a2a3"] = 0.65
                probs["e2e4"] = 0.25
                s = sum(probs.values())
                out.append(
                    Prediction(
                        move_probs={m: p / s for m, p in probs.items()},
                        wdl=(0.50, 0.30, 0.20),
                        think_s=3.0,
                        resign_prob=0.0,
                    )
                )
            return out

    class _FakeSf:
        def evaluate(
            self,
            board: chess.Board,
            candidate_ucis: list[str],
            *,
            classify_blunders: bool = False,
            blunder_reply_nodes: int = 0,
        ) -> MultiHorizonResult:
            evals: list[CandidateEval] = []
            for u in candidate_ucis:
                if u == "a2a3":
                    evals.append(CandidateEval(move_uci=u, cp=-350, mate=None, wdl_expected=0.12, pv=(u,)))
                elif u == "e2e4":
                    evals.append(CandidateEval(move_uci=u, cp=25, mate=None, wdl_expected=0.54, pv=(u,)))
                else:
                    evals.append(CandidateEval(move_uci=u, cp=-10, mate=None, wdl_expected=0.48, pv=(u,)))
            anns = classify_candidates(evals)
            return MultiHorizonResult(horizon_evals={16000: evals}, annotations=anns, blunder_types={})

        def close(self) -> None:
            return None

    def _make_pos(elo: int, clk: float) -> EvalPosition:
        return EvalPosition.from_fen(
            chess.STARTING_FEN,
            self_elo=elo,
            opp_elo=elo,
            tc_base=300,
            tc_inc=0,
            self_clock_before=clk,
            opp_clock_before=clk,
        )

    wrapped = Sys2RerankedAdapter(
        _BlunderBiasAdapter(),
        PonderSys2Reranker(),
        stockfish_path=None,
        keep_horizons=(True, True, True, False),
        elo_tactical_floor=2000,
        elo_tactical_max_beta=0.020,
        device="cpu",
    )
    wrapped._sf = _FakeSf()  # type: ignore[assignment]

    # At <= 2000 Elo, tactical beta is 0: prior preference for a2a3 is preserved.
    p_1900 = wrapped.predict(_make_pos(1900, 120.0))
    assert p_1900.move_probs["a2a3"] > p_1900.move_probs["e2e4"]

    # At 2800 Elo with ample clock, the 375cp blunder a2a3 is heavily suppressed below e2e4.
    p_2800_calm = wrapped.predict(_make_pos(2800, 120.0))
    assert p_2800_calm.move_probs["e2e4"] > 0.50
    assert p_2800_calm.move_probs["a2a3"] < 0.05

    # Under 2s time trouble at 2800 Elo, tactical beta relaxes so a2a3 retains more mass than when calm.
    p_2800_scramble = wrapped.predict(_make_pos(2800, 2.0))
    assert p_2800_scramble.move_probs["a2a3"] > p_2800_calm.move_probs["a2a3"]


def test_sys2_wrapper_avoids_repetition_when_ahead_only() -> None:
    from ponder.models.sys2.features import CandidateEval, MultiHorizonResult, classify_candidates

    # After 1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6, playing 4.Ng1 reaches startpos for the 3rd time.
    prefix = ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6")
    b = chess.Board()
    for u in prefix:
        b.push_uci(u)
    fen = b.fen()

    class _RepBiasAdapter(BaseAdapter):
        name = "stub_rep"

        def __init__(self, wdl: tuple[float, float, float]) -> None:
            self._wdl = wdl

        def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
            out: list[Prediction] = []
            for pos in positions:
                bd = chess.Board(pos.fen)
                moves = [m.uci() for m in bd.legal_moves]
                probs = {m: 0.01 for m in moves}
                probs["f3g1"] = 0.60  # triggers 3-fold repetition
                probs["e2e4"] = 0.25  # sound non-repeating move
                s = sum(probs.values())
                out.append(
                    Prediction(
                        move_probs={m: p / s for m, p in probs.items()},
                        wdl=self._wdl,
                        think_s=2.0,
                        resign_prob=0.0,
                    )
                )
            return out

    class _FlatSf:
        def __init__(self, cp: int) -> None:
            self._cp = cp

        def evaluate(
            self,
            board: chess.Board,
            candidate_ucis: list[str],
            *,
            classify_blunders: bool = False,
            blunder_reply_nodes: int = 0,
        ) -> MultiHorizonResult:
            wdl_exp = 0.75 if self._cp > 0 else 0.20
            evals = [
                CandidateEval(move_uci=u, cp=self._cp, mate=None, wdl_expected=wdl_exp, pv=(u,))
                for u in candidate_ucis
            ]
            return MultiHorizonResult(horizon_evals={16000: evals}, annotations=classify_candidates(evals), blunder_types={})

        def close(self) -> None:
            return None

    pos = EvalPosition.from_fen(
        fen,
        moves_prefix=prefix,
        self_elo=2800,
        opp_elo=2800,
        tc_base=300,
        tc_inc=0,
        self_clock_before=120.0,
        opp_clock_before=120.0,
    )

    winning = Sys2RerankedAdapter(
        _RepBiasAdapter((0.70, 0.20, 0.10)),
        PonderSys2Reranker(),
        stockfish_path=None,
        keep_horizons=(True, True, True, False),
        elo_tactical_floor=2000,
        elo_tactical_max_beta=0.020,
        device="cpu",
    )
    winning._sf = _FlatSf(cp=200)  # type: ignore[assignment]
    p_win = winning.predict(pos)
    assert p_win.move_probs["e2e4"] > p_win.move_probs["f3g1"]

    losing = Sys2RerankedAdapter(
        _RepBiasAdapter((0.10, 0.20, 0.70)),
        PonderSys2Reranker(),
        stockfish_path=None,
        keep_horizons=(True, True, True, False),
        elo_tactical_floor=2000,
        elo_tactical_max_beta=0.020,
        device="cpu",
    )
    losing._sf = _FlatSf(cp=-300)  # type: ignore[assignment]
    p_loss = losing.predict(pos)
    assert p_loss.move_probs["f3g1"] > p_loss.move_probs["e2e4"]


