from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from ponder.models.sys1 import (
    CANONICAL_MOVES,
    HISTORY_FEAT_DIM,
    HISTORY_LEN,
    MOVE_TO_IDX,
    SQUARE_FEAT_DIM,
    TEMPORAL_FEAT_DIM,
    THINK_BINS,
    THINK_BIN_CENTERS,
    VOCAB_SIZE,
    PonderSys1Model,
    Sys1Config,
    canonicalize_board,
    canonicalize_move,
    encode_position,
    think_probs_to_seconds,
    think_s_to_bin,
    uncanonicalize_move,
)
from ponder.schema import EvalPosition, GameRecord, extract_position


def _sample_game(*, with_clocks: bool = True) -> GameRecord:
    moves = (
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "f1b5",
        "a7a6",
        "b5a4",
        "g8f6",
        "e1g1",
        "f8e7",
        "f1e1",
        "b7b5",
        "a4b3",
        "d7d6",
        "c2c3",
        "e8g8",
        "h2h3",
        "c6a5",
        "b3c2",
        "c7c5",
        "d2d4",
        "d8c7",
        "b1d2",
        "c5d4",
        "c3d4",
        "a5c6",
    )
    clocks = tuple(float(300 - i * 4) for i in range(len(moves))) if with_clocks else ()
    return GameRecord(
        game_id="sys1_test_game",
        month="2026-09",
        white="alice",
        black="bob",
        white_elo=1850,
        black_elo=1790,
        tc_base=300,
        tc_inc=2,
        result="1-0",
        termination="normal",
        moves=moves,
        clocks_after=clocks,
    )


def _small_config(arm: str) -> Sys1Config:
    if arm == "looped_gab":
        return Sys1Config.for_arm(
            "looped_gab",
            d_model=64,
            n_heads=4,
            n_layers=2,
            n_loops=3,
            d_ff=128,
            policy_head_dim=32,
            dropout=0.0,
        )
    return Sys1Config.for_arm(
        arm,  # type: ignore[arg-type]
        d_model=64,
        n_heads=4,
        n_layers=2,
        n_loops=1,
        d_ff=128,
        policy_head_dim=32,
        dropout=0.0,
    )


def test_canonical_vocab_invariants() -> None:
    assert VOCAB_SIZE == 1858
    assert len(CANONICAL_MOVES) == 1858
    assert len(MOVE_TO_IDX) == 1858
    assert len(set(CANONICAL_MOVES)) == 1858

    for idx, uci in enumerate(CANONICAL_MOVES):
        assert MOVE_TO_IDX[uci] == idx

    # Queen promotions map cleanly to their 4-char base move; underpromotions stay distinct.
    assert MOVE_TO_IDX["e7e8q"] == MOVE_TO_IDX["e7e8"]
    assert MOVE_TO_IDX["a7b8q"] == MOVE_TO_IDX["a7b8"]
    assert "e7e8q" in MOVE_TO_IDX
    assert MOVE_TO_IDX.get("e7e8q") == MOVE_TO_IDX["e7e8"]

    under = {MOVE_TO_IDX["e7e8n"], MOVE_TO_IDX["e7e8b"], MOVE_TO_IDX["e7e8r"]}
    assert len(under) == 3
    assert MOVE_TO_IDX["e7e8"] not in under

    with pytest.raises(KeyError):
        _ = MOVE_TO_IDX["e2e4q"]


def test_canonicalization_roundtrip_white_and_black() -> None:
    sample_ucis = ("e2e4", "e1g1", "e8c8", "g8f6", "e7e8q", "e2e1q", "a7b8n", "h2g1r")
    for flip in (False, True):
        for uci in sample_ucis:
            canon = canonicalize_move(uci, flip)
            back = uncanonicalize_move(canon, flip)
            assert back == uci

    assert canonicalize_move("e8g8", True) == "e1g1"
    assert canonicalize_move("e2e1q", True) == "e7e8q"
    assert canonicalize_move("a2b1n", True) == "a7b8n"
    assert canonicalize_move("e2e4", False) == "e2e4"

    # Verify board canonicalization covers legal moves 1-to-1 on both White and Black turns.
    fens = (
        chess.STARTING_FEN,
        "r3k2r/pPpq1ppp/2n2n2/2b1p3/2B1P3/5N2/PpPP1PPP/R3K2R w KQkq - 0 1",
        "r3k2r/pPpq1ppp/2n2n2/2b1p3/2B1P3/5N2/PpPP1PPP/R3K2R b KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3",
    )
    for fen in fens:
        board = chess.Board(fen)
        canon, flip = canonicalize_board(board)
        assert flip == (board.turn == chess.BLACK)
        assert canon.turn == chess.WHITE

        expected_canon = {canonicalize_move(mv.uci(), flip) for mv in board.legal_moves}
        actual_canon = {mv.uci() for mv in canon.legal_moves}
        assert actual_canon == expected_canon
        for uci in actual_canon:
            idx = MOVE_TO_IDX[uci]
            assert 0 <= idx < VOCAB_SIZE


def test_think_bin_helpers() -> None:
    assert THINK_BIN_CENTERS.shape == (THINK_BINS,)
    assert THINK_BIN_CENTERS.dtype == np.float32
    assert float(THINK_BIN_CENTERS[0]) == 0.0
    assert float(THINK_BIN_CENTERS[-1]) == pytest.approx(300.0)
    assert np.all(np.diff(THINK_BIN_CENTERS) > 0.0)

    for k in range(THINK_BINS):
        assert think_s_to_bin(float(THINK_BIN_CENTERS[k])) == k
    assert think_s_to_bin(-5.0) == 0
    assert think_s_to_bin(999.0) == THINK_BINS - 1

    one_hot = np.zeros(THINK_BINS, dtype=np.float32)
    one_hot[12] = 1.0
    assert think_probs_to_seconds(one_hot) == pytest.approx(float(THINK_BIN_CENTERS[12]), rel=1e-5)

    batch = np.zeros((2, THINK_BINS), dtype=np.float32)
    batch[0, 0] = 1.0
    batch[1, -1] = 1.0
    secs = think_probs_to_seconds(batch)
    assert isinstance(secs, np.ndarray)
    assert secs.shape == (2,)
    assert float(secs[0]) == pytest.approx(0.0)
    assert float(secs[1]) == pytest.approx(300.0)


def test_encode_position_white_black_history_and_missing_clocks() -> None:
    game = _sample_game(with_clocks=True)

    # Ply 0: empty history, White to move.
    pos0 = extract_position(game, 0)
    enc0 = encode_position(pos0)
    assert enc0["board_feats"].shape == (64, SQUARE_FEAT_DIM)
    assert enc0["board_feats"].dtype == np.float32
    assert enc0["temporal_feats"].shape == (TEMPORAL_FEAT_DIM,)
    assert enc0["temporal_feats"].dtype == np.float32
    assert enc0["history_feats"].shape == (HISTORY_LEN, HISTORY_FEAT_DIM)
    assert enc0["history_mask"].shape == (HISTORY_LEN,)
    assert enc0["history_mask"].dtype == np.bool_
    assert enc0["legal_mask"].shape == (VOCAB_SIZE,)
    assert enc0["legal_mask"].dtype == np.bool_
    assert enc0["flip"] is False
    assert not enc0["history_mask"].any()
    assert np.all(enc0["history_feats"] == 0.0)
    assert int(enc0["legal_mask"].sum()) == 20

    # Ply 5: Black to move, 5 valid history moves right-padded to 20.
    pos5 = extract_position(game, 5)
    enc5 = encode_position(pos5)
    assert enc5["flip"] is True
    assert enc5["history_mask"][:5].all()
    assert not enc5["history_mask"][5:].any()
    assert np.all(enc5["history_feats"][5:] == 0.0)
    # Move 0 was White's e2e4 -> opponent move from Black's POV -> is_self_move == 0.0.
    assert enc5["history_feats"][0, 11] == 0.0
    # Move 1 was Black's e7e5 -> self move from Black's POV -> is_self_move == 1.0.
    assert enc5["history_feats"][1, 11] == 1.0
    canon_target = canonicalize_move(pos5.target_move, enc5["flip"])
    assert enc5["legal_mask"][MOVE_TO_IDX[canon_target]]

    # Ply 25 (> HISTORY_LEN): Black to move, full 20-move history window.
    pos25 = extract_position(game, 25)
    enc25 = encode_position(pos25)
    assert enc25["flip"] is True
    assert enc25["history_mask"].all()
    assert np.all(np.isfinite(enc25["board_feats"]))
    assert np.all(np.isfinite(enc25["temporal_feats"]))
    assert np.all(np.isfinite(enc25["history_feats"]))

    # Missing clocks fall back cleanly to 0.5 clock fraction.
    game_noclk = _sample_game(with_clocks=False)
    pos_noclk = extract_position(game_noclk, 6)
    enc_noclk = encode_position(pos_noclk)
    assert float(enc_noclk["temporal_feats"][12]) == pytest.approx(0.5)
    assert float(enc_noclk["temporal_feats"][13]) == pytest.approx(0.5)
    assert np.all(np.isfinite(enc_noclk["temporal_feats"]))

    # Repetition signal in channel 17.
    rep_pos = EvalPosition(
        game_id="rep",
        month="2026-09",
        ply=4,
        fen=chess.STARTING_FEN,
        moves_prefix=("g1f3", "g8f6", "f3g1", "f6g8"),
        clocks_prefix=(),
        think_prefix=(),
        target_move="e2e4",
        target_think_s=None,
        target_resign=False,
        mover_outcome=0,
        self_elo=1600,
        opp_elo=1600,
        tc_base=300,
        tc_inc=0,
        self_clock_before=None,
        opp_clock_before=None,
        speed="blitz",
        clock_band=None,
        think_band=None,
        under_30s=None,
        phase="opening",
    )
    enc_rep = encode_position(rep_pos)
    assert float(enc_rep["board_feats"][0, 17]) >= 0.5


@pytest.mark.parametrize("arm", ["fixed_gab", "history_gab", "looped_gab"])
def test_all_arms_parameter_count_matched(arm: str) -> None:
    cfg = Sys1Config.for_arm(arm)  # type: ignore[arg-type]
    model = PonderSys1Model(cfg)
    n_params = model.count_parameters()
    assert 20_000_000 <= n_params <= 26_000_000, f"{arm} has {n_params:,} params"
    assert model.count_parameters(trainable_only=True) == n_params
    if arm == "looped_gab":
        assert cfg.n_layers == 4
        assert cfg.n_loops == 3
        assert cfg.effective_layers == 12


@pytest.mark.parametrize("arm", ["fixed_gab", "history_gab", "looped_gab"])
def test_forward_shapes_and_finite_gradients(arm: str) -> None:
    torch.manual_seed(42)
    cfg = _small_config(arm)
    model = PonderSys1Model(cfg)
    model.train()

    assert model.policy_head.MOVE_FROM_IDX.shape == (VOCAB_SIZE,)
    assert model.policy_head.MOVE_TO_IDX.shape == (VOCAB_SIZE,)
    assert model.policy_head.MOVE_PROMO_IDX.shape == (VOCAB_SIZE,)

    bsz = 3
    board_feats = torch.randn(bsz, 64, SQUARE_FEAT_DIM)
    temporal_feats = torch.randn(bsz, TEMPORAL_FEAT_DIM)
    history_feats = torch.randn(bsz, HISTORY_LEN, HISTORY_FEAT_DIM)
    history_mask = torch.zeros(bsz, HISTORY_LEN, dtype=torch.bool)
    history_mask[0, :6] = True
    history_mask[1, :15] = True
    history_mask[2, :1] = True

    out = model(board_feats, temporal_feats, history_feats=history_feats, history_mask=history_mask)
    assert out.policy_logits.shape == (bsz, VOCAB_SIZE)
    assert out.wdl_logits.shape == (bsz, 3)
    assert out.resign_logit.shape == (bsz,)
    assert out.think_logits.shape == (bsz, THINK_BINS)

    for tensor in (out.policy_logits, out.wdl_logits, out.resign_logit, out.think_logits):
        assert torch.isfinite(tensor).all()

    loss = (
        out.policy_logits.pow(2).mean()
        + out.wdl_logits.pow(2).mean()
        + out.resign_logit.pow(2).mean()
        + out.think_logits.pow(2).mean()
    )
    loss.backward()

    nonzero_grads = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"
            if param.grad.abs().sum().item() > 0.0:
                nonzero_grads += 1
    assert nonzero_grads > 0


@pytest.mark.parametrize("arm", ["history_gab", "looped_gab"])
def test_empty_history_mask_no_nan_and_exact_identity(arm: str) -> None:
    torch.manual_seed(7)
    cfg = _small_config(arm)
    model = PonderSys1Model(cfg)
    model.eval()

    bsz = 2
    board_feats = torch.randn(bsz, 64, SQUARE_FEAT_DIM)
    temporal_feats = torch.randn(bsz, TEMPORAL_FEAT_DIM)
    history_feats = torch.randn(bsz, HISTORY_LEN, HISTORY_FEAT_DIM)
    empty_mask = torch.zeros(bsz, HISTORY_LEN, dtype=torch.bool)
    valid_mask = torch.ones(bsz, HISTORY_LEN, dtype=torch.bool)

    # Zero-initialized cross-attn output projection makes init with history match None exactly.
    out_none = model(board_feats, temporal_feats, history_feats=None, history_mask=None)
    out_valid_init = model(
        board_feats, temporal_feats, history_feats=history_feats, history_mask=valid_mask
    )
    torch.testing.assert_close(out_none.policy_logits, out_valid_init.policy_logits)
    torch.testing.assert_close(out_none.wdl_logits, out_valid_init.wdl_logits)

    # Even with non-zero cross-attn output weights, all-False mask must be exact identity & NaN-free.
    with torch.no_grad():
        for block in model.blocks:
            if block.cross_attn is not None:
                block.cross_attn.o_proj.weight.normal_(0.0, 0.05)

    out_none2 = model(board_feats, temporal_feats, history_feats=None, history_mask=None)
    out_empty = model(
        board_feats, temporal_feats, history_feats=history_feats, history_mask=empty_mask
    )
    torch.testing.assert_close(out_none2.policy_logits, out_empty.policy_logits)
    torch.testing.assert_close(out_none2.wdl_logits, out_empty.wdl_logits)
    torch.testing.assert_close(out_none2.resign_logit, out_empty.resign_logit)
    torch.testing.assert_close(out_none2.think_logits, out_empty.think_logits)

    # Backward pass with all-empty and mixed empty/non-empty history masks stays finite.
    model.train()
    for mask in (empty_mask, torch.tensor([[False] * HISTORY_LEN, [True] * 4 + [False] * 16])):
        model.zero_grad(set_to_none=True)
        out = model(board_feats, temporal_feats, history_feats=history_feats, history_mask=mask)
        loss = (
            out.policy_logits.mean()
            + out.wdl_logits.mean()
            + out.resign_logit.mean()
            + out.think_logits.mean()
        )
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN/Inf grad on empty mask in {name}"


@pytest.mark.parametrize("arm", ["fixed_gab", "history_gab", "looped_gab"])
def test_checkpoint_save_load_roundtrip(tmp_path: Path, arm: str) -> None:
    torch.manual_seed(123)
    cfg = _small_config(arm)
    model = PonderSys1Model(cfg)
    model.eval()

    ckpt_path = tmp_path / f"{arm}.pt"
    saved = model.save_checkpoint(ckpt_path, metadata={"step": 42, "arm": arm})
    assert saved == ckpt_path
    assert ckpt_path.exists()

    loaded = PonderSys1Model.load_checkpoint(ckpt_path, map_location="cpu")
    loaded.eval()
    assert loaded.config == model.config
    assert loaded.metadata == {"step": 42, "arm": arm}

    board_feats = torch.randn(2, 64, SQUARE_FEAT_DIM)
    temporal_feats = torch.randn(2, TEMPORAL_FEAT_DIM)
    history_feats = torch.randn(2, HISTORY_LEN, HISTORY_FEAT_DIM)
    history_mask = torch.ones(2, HISTORY_LEN, dtype=torch.bool)

    with torch.no_grad():
        out1 = model(board_feats, temporal_feats, history_feats, history_mask)
        out2 = loaded(board_feats, temporal_feats, history_feats, history_mask)

    torch.testing.assert_close(out1.policy_logits, out2.policy_logits)
    torch.testing.assert_close(out1.wdl_logits, out2.wdl_logits)
    torch.testing.assert_close(out1.resign_logit, out2.resign_logit)
    torch.testing.assert_close(out1.think_logits, out2.think_logits)
