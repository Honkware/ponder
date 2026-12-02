from __future__ import annotations

import json
from pathlib import Path

import chess
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from ponder.eval.adapters.base import load_adapter
from ponder.eval.adapters.ponder_sys1 import PonderSys1Adapter
from ponder.models.sys1.encoding import (
    MOVE_TO_IDX,
    canonicalize_move,
)
from ponder.schema import (
    EvalPosition,
    GameRecord,
    extract_position,
    write_positions_parquet,
)
from ponder.train.muon import ModelEMA, NorMuonAdamW, newton_schulz_5
from ponder.train.train_sys1 import (
    Sys1ParquetDataset,
    TrainSys1Config,
    train_sys1,
)


def _sample_games(month: str) -> list[GameRecord]:
    return [
        GameRecord(
            game_id=f"g1_{month}",
            month=month,
            white="alice",
            black="bob",
            white_elo=1850,
            black_elo=1820,
            tc_base=300,
            tc_inc=3,
            result="1-0",
            termination="Normal",
            moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"),
            clocks_after=(300.0, 300.0, 299.0, 297.5, 296.0, 295.0, 292.0, 290.0),
        ),
        GameRecord(
            game_id=f"g2_{month}",
            month=month,
            white="carol",
            black="dave",
            white_elo=1500,
            black_elo=1540,
            tc_base=600,
            tc_inc=0,
            result="0-1",
            termination="Normal",
            moves=("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7"),
            clocks_after=(600.0, 600.0, 595.0, 592.0, 588.0, 580.0, 570.0, 560.0),
        ),
        GameRecord(
            game_id=f"g3_{month}",
            month=month,
            white="erin",
            black="frank",
            white_elo=2100,
            black_elo=2080,
            tc_base=180,
            tc_inc=2,
            result="1/2-1/2",
            termination="Normal",
            moves=("c2c4", "g8f6", "b1c3", "e7e5", "g2g3", "f8b4", "f1g2", "e8g8"),
            clocks_after=(180.0, 180.0, 179.0, 178.0, 176.0, 174.0, 170.0, 168.0),
        ),
    ]


def _extract_sample_positions(month: str) -> list[EvalPosition]:
    positions: list[EvalPosition] = []
    for game in _sample_games(month):
        for ply in range(len(game.moves)):
            positions.append(extract_position(game, ply))
    # Include a terminal resignation example to exercise the resign head.
    positions.append(extract_position(_sample_games(month)[1], len(_sample_games(month)[1].moves), terminal_resign=True))
    return positions


def _write_distilled_shard(
    positions: list[EvalPosition],
    path: Path,
    *,
    use_ucis: bool = False,
) -> None:
    rows = []
    for pos in positions:
        row = pos.to_dict()
        board = chess.Board(pos.fen)
        flip = board.turn == chess.BLACK
        legal = [mv.uci() for mv in board.legal_moves]
        if pos.target_resign or not legal:
            if use_ucis:
                row["teacher_move_ucis"] = []
            else:
                row["teacher_move_idxs"] = []
            row["teacher_move_probs"] = []
            row["teacher_wdl"] = [0.05, 0.05, 0.90]
            row["teacher_think_s"] = None
        else:
            ordered = [pos.target_move] + [m for m in legal if m != pos.target_move][:7]
            weights = [0.65] + [0.35 / max(1, len(ordered) - 1)] * (len(ordered) - 1)
            if use_ucis:
                row["teacher_move_ucis"] = ordered
            else:
                row["teacher_move_idxs"] = [
                    int(MOVE_TO_IDX[canonicalize_move(m, flip)]) for m in ordered
                ]
            row["teacher_move_probs"] = [float(w) for w in weights]
            if pos.mover_outcome == 1:
                row["teacher_wdl"] = [0.75, 0.15, 0.10]
            elif pos.mover_outcome == 0:
                row["teacher_wdl"] = [0.25, 0.50, 0.25]
            else:
                row["teacher_wdl"] = [0.10, 0.15, 0.75]
            row["teacher_think_s"] = (
                float(pos.target_think_s) if pos.target_think_s is not None else 2.5
            )
        rows.append(row)

    table = pa.Table.from_pylist(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def test_newton_schulz_5_near_orthogonal() -> None:
    torch.manual_seed(42)
    for shape in ((64, 128), (128, 64)):
        g = torch.randn(shape, dtype=torch.float32)
        g_svals = torch.linalg.svdvals(g)
        g_cond = float(g_svals.max() / g_svals.min())

        for use_bf16 in (False, True):
            u = newton_schulz_5(g, steps=5, use_bf16=use_bf16).float()
            assert u.shape == shape
            assert torch.isfinite(u).all()

            u_svals = torch.linalg.svdvals(u)
            assert float(u_svals.min()) > 0.65
            assert float(u_svals.max()) < 1.20
            u_cond = float(u_svals.max() / u_svals.min())
            assert u_cond < 2.0
            assert u_cond < 0.5 * g_cond

            gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
            eye = torch.eye(min(shape), dtype=torch.float32)
            raw_err = float((gram - eye).norm() / eye.norm())
            assert raw_err < 0.38


def test_normuon_adamw_reduces_loss_and_routes_params() -> None:
    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_emb = nn.Embedding(32, 64)
            self.fc1 = nn.Linear(64, 64, bias=True)
            self.norm = nn.LayerNorm(64)
            self.fc2 = nn.Linear(64, 64, bias=False)
            self.policy_head = nn.Linear(64, 8, bias=True)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            h = self.token_emb(idx).mean(dim=1)
            h = torch.relu(self.norm(self.fc1(h)))
            h = torch.relu(self.fc2(h))
            return self.policy_head(h)

    torch.manual_seed(7)
    model = ToyNet()
    opt = NorMuonAdamW.from_model(model, lr_muon=0.03, lr_adam=3e-3, min_muon_dim=64)

    muon_groups = [g for g in opt.param_groups if g.get("use_muon")]
    adam_groups = [g for g in opt.param_groups if not g.get("use_muon")]
    assert len(muon_groups) == 1
    muon_ids = {id(p) for p in muon_groups[0]["params"]}
    assert muon_ids == {id(model.fc1.weight), id(model.fc2.weight)}

    adam_ids = {id(p) for g in adam_groups for p in g["params"]}
    assert id(model.token_emb.weight) in adam_ids
    assert id(model.policy_head.weight) in adam_ids
    assert id(model.norm.weight) in adam_ids
    assert id(model.fc1.bias) in adam_ids

    x = torch.randint(0, 32, (64, 4))
    y = torch.randint(0, 8, (64,))
    loss_fn = nn.CrossEntropyLoss()

    init_loss = float(loss_fn(model(x), y).item())
    final_loss = init_loss
    for step in range(30):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        if step == 15:
            saved = opt.state_dict()
            opt.load_state_dict(saved)

    assert final_loss < 0.25 * init_loss


def test_model_ema_decay_ramp_and_swap_in() -> None:
    torch.manual_seed(0)
    model = nn.Linear(16, 4)
    ema = ModelEMA(model, decay=0.99)

    assert pytest.approx(ema.current_decay(), abs=1e-6) == 1.0 / 10.0

    with torch.no_grad():
        orig_w = model.weight.clone()
        model.weight.add_(2.0)
    ema.update(model)
    assert ema.step == 1
    assert pytest.approx(ema.current_decay(), abs=1e-6) == 2.0 / 11.0

    # At step 0 decay was 0.1, so shadow = 0.1 * orig + 0.9 * (orig + 2) = orig + 1.8.
    expected = orig_w + 1.8
    assert torch.allclose(ema.shadow["weight"], expected, atol=1e-5)

    live_before = model.weight.clone()
    with ema.swap_in(model):
        assert torch.allclose(model.weight, expected, atol=1e-5)
    assert torch.allclose(model.weight, live_before, atol=1e-6)

    state = ema.state_dict()
    ema2 = ModelEMA(model, decay=0.5)
    ema2.load_state_dict(state)
    assert ema2.step == ema.step
    assert ema2.decay == ema.decay
    assert torch.allclose(ema2.shadow["weight"], ema.shadow["weight"])


def test_pre_cutoff_leakage_guard_raises_on_post_cutoff_month(tmp_path: Path) -> None:
    ok_positions = _extract_sample_positions("2026-08")[:4]
    leaked_positions = _extract_sample_positions("2026-09")[:2]
    leaked_path = tmp_path / "leaked.parquet"
    write_positions_parquet(ok_positions + leaked_positions, leaked_path, cutoff=None)

    with pytest.raises(ValueError, match="2026-09"):
        Sys1ParquetDataset([leaked_path], max_train_month="2026-08")

    cfg = TrainSys1Config(
        arm="fixed_gab",
        train_shards=(str(leaked_path),),
        out_dir=str(tmp_path / "out"),
        steps=2,
        batch_size=4,
        d_model=64,
        n_layers=2,
        device="cpu",
        max_train_month="2026-08",
    )
    with pytest.raises(ValueError, match="2026-09"):
        train_sys1(cfg)


@pytest.mark.parametrize("arm", ["fixed_gab", "history_gab", "looped_gab"])
def test_train_sys1_end_to_end_and_adapter(tmp_path: Path, arm: str) -> None:
    distill_idx_path = tmp_path / "train_distill_idx.parquet"
    distill_uci_path = tmp_path / "train_distill_uci.parquet"
    raw_path = tmp_path / "train_raw.parquet"
    val_path = tmp_path / "val_post_cutoff.parquet"

    pos_jul = _extract_sample_positions("2026-07")
    pos_aug = _extract_sample_positions("2026-08")
    pos_sep = _extract_sample_positions("2026-09")

    _write_distilled_shard(pos_jul[:12], distill_idx_path, use_ucis=False)
    _write_distilled_shard(pos_jul[12:], distill_uci_path, use_ucis=True)
    write_positions_parquet(pos_aug, raw_path, cutoff=None)
    write_positions_parquet(pos_sep, val_path, cutoff="2026-08")

    out_dir = tmp_path / f"run_{arm}"
    cfg = TrainSys1Config(
        arm=arm,
        train_shards=(str(distill_idx_path), str(distill_uci_path), str(raw_path)),
        val_parquet=str(val_path),
        out_dir=str(out_dir),
        steps=10,
        batch_size=8,
        grad_accum=1,
        lr_muon=0.02,
        lr_adam=3e-3,
        warmup_steps=2,
        distill_alpha=0.5,
        ema_decay=0.95,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_loops=2 if arm == "looped_gab" else 1,
        val_every=5,
        log_every=2,
        save_every=0,
        seed=13,
        device="cpu",
        max_train_month="2026-08",
    )

    summary = train_sys1(cfg)
    assert summary["steps"] == 10
    assert summary["initial_loss"] is not None
    assert summary["final_loss"] is not None
    assert summary["final_loss"] < summary["initial_loss"]
    assert summary["best_val_loss"] is not None
    assert Path(summary["best_checkpoint"]).exists()
    assert Path(summary["latest_checkpoint"]).exists()
    assert Path(summary["metrics_path"]).exists()

    lines = Path(summary["metrics_path"]).read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line)["event"] for line in lines]
    assert "train" in events
    assert "val" in events

    # Verify resume from latest.pt advances cleanly.
    resumed = train_sys1(
        TrainSys1Config(
            arm=arm,
            train_shards=(str(distill_idx_path), str(raw_path)),
            val_parquet=str(val_path),
            out_dir=str(out_dir),
            steps=12,
            batch_size=8,
            lr_muon=0.01,
            lr_adam=2e-3,
            warmup_steps=1,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_loops=2 if arm == "looped_gab" else 1,
            val_every=2,
            resume=str(out_dir / "latest.pt"),
            device="cpu",
        )
    )
    assert resumed["steps"] == 12

    # Verify PonderSys1Adapter loads EMA weights and emits valid normalized legal predictions.
    adapter = PonderSys1Adapter(checkpoint=summary["best_checkpoint"], device="cpu", batch_size=4)
    assert adapter.name == f"ponder_sys1_{arm}"

    # Also test registry loading via load_adapter("ponder_sys1", ...).
    reg_adapter = load_adapter("ponder_sys1", device="cpu", checkpoint=summary["best_checkpoint"])
    assert isinstance(reg_adapter, PonderSys1Adapter)

    # Include a White-to-move, Black-to-move, and queen-promotion position.
    promo_pos = EvalPosition(
        game_id="promo_test",
        month="2026-09",
        ply=60,
        fen="4k3/4P3/8/8/8/8/8/4K3 w - - 0 31",
        moves_prefix=(),
        clocks_prefix=(),
        think_prefix=(),
        target_move="e7e8q",
        target_think_s=1.5,
        target_resign=False,
        mover_outcome=1,
        self_elo=1800,
        opp_elo=1800,
        tc_base=300,
        tc_inc=0,
        self_clock_before=120.0,
        opp_clock_before=115.0,
        speed="blitz",
        clock_band="moderate",
        think_band="1_2s",
        under_30s=False,
        phase="endgame",
    )
    test_positions = [pos_sep[0], pos_sep[1], promo_pos]
    preds = adapter.predict_batch(test_positions)
    assert len(preds) == len(test_positions)

    for pos, pred in zip(test_positions, preds, strict=True):
        board = chess.Board(pos.fen)
        legal_set = {mv.uci() for mv in board.legal_moves}
        assert set(pred.move_probs.keys()) == legal_set
        assert abs(sum(pred.move_probs.values()) - 1.0) < 1e-5
        assert all(p >= 0.0 for p in pred.move_probs.values())
        assert pred.wdl is not None and len(pred.wdl) == 3
        assert abs(sum(pred.wdl) - 1.0) < 1e-5
        assert all(0.0 <= v <= 1.0 for v in pred.wdl)
        assert pred.resign_prob is not None and 0.0 <= pred.resign_prob <= 1.0
        assert pred.think_s is not None and pred.think_s >= 0.0


def test_train_sys1_multi_cache_and_warm_start(tmp_path: Path) -> None:
    from ponder.train.train_sys1 import build_or_load_encoded_cache

    pos_jul = _extract_sample_positions("2026-07")
    pos_aug = _extract_sample_positions("2026-08")
    pos_sep = _extract_sample_positions("2026-09")

    shard_a = tmp_path / "a.parquet"
    shard_b = tmp_path / "b.parquet"
    val_p = tmp_path / "val.parquet"
    write_positions_parquet(pos_jul, shard_a, cutoff=None)
    write_positions_parquet(pos_aug, shard_b, cutoff=None)
    write_positions_parquet(pos_sep, val_p, cutoff="2026-08")

    cache_a = tmp_path / "cache_a.pt"
    cache_b = tmp_path / "cache_b.pt"
    val_cache = tmp_path / "val_cache.pt"
    build_or_load_encoded_cache([shard_a], cache_a, max_train_month="2026-08", workers=1)
    build_or_load_encoded_cache([shard_b], cache_b, max_train_month="2026-08", workers=1)
    build_or_load_encoded_cache([val_p], val_cache, max_train_month=None, workers=1)

    run1 = train_sys1(
        TrainSys1Config(
            arm="history_gab",
            train_cache=(str(cache_a), str(cache_b)),
            val_cache=str(val_cache),
            out_dir=str(tmp_path / "run1"),
            steps=4,
            batch_size=8,
            lr_muon=0.02,
            lr_adam=3e-3,
            warmup_steps=1,
            d_model=64,
            n_layers=2,
            n_heads=4,
            val_every=4,
            device="cpu",
        )
    )
    assert run1["train_rows"] == len(pos_jul) + len(pos_aug)
    assert run1["steps"] == 4

    run2 = train_sys1(
        TrainSys1Config(
            arm="history_gab",
            train_cache=(str(cache_a), str(cache_b)),
            val_cache=str(val_cache),
            out_dir=str(tmp_path / "run2"),
            steps=3,
            batch_size=8,
            lr_muon=0.01,
            lr_adam=2e-3,
            warmup_steps=1,
            d_model=64,
            n_layers=2,
            n_heads=4,
            val_every=3,
            resume=run1["best_checkpoint"],
            resume_weights_only=True,
            device="cpu",
        )
    )
    assert run2["steps"] == 3
    assert run2["best_val_loss"] is not None


def test_distill_temporal_enriches_and_blends(tmp_path: Path) -> None:
    import numpy as np

    from ponder.train.distill_temporal import enrich_cache_with_temporal
    from ponder.train.train_sys1 import build_or_load_encoded_cache

    positions = _extract_sample_positions("2026-07")
    distill_pq = tmp_path / "distill.parquet"
    human_pq = tmp_path / "human.parquet"
    _write_distilled_shard(positions, distill_pq, use_ucis=False)
    write_positions_parquet(positions, human_pq, cutoff=None)

    base_cache = tmp_path / "distill_base.pt"
    build_or_load_encoded_cache([distill_pq], base_cache, max_train_month="2026-08", workers=1)

    def _mock_runner(batch: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
        bsz = batch["board_history"].shape[0]
        return (
            np.zeros((bsz, 4096), dtype=np.float32),
            np.tile(np.array([[0.2, 0.3, 0.5]], dtype=np.float32), (bsz, 1)),
            np.full((bsz,), -2.0, dtype=np.float32),
            np.full((bsz,), -4.0, dtype=np.float32),
            np.zeros((bsz, 121), dtype=np.float32),
            np.zeros((bsz, 64, 121), dtype=np.float32),
            np.zeros((bsz, 64, 121), dtype=np.float32),
            np.zeros((bsz, 8, 4), dtype=np.float32),
        )

    ens_out = tmp_path / "ens.pt"
    enrich_cache_with_temporal(
        parquet_path=distill_pq,
        in_cache_path=base_cache,
        out_cache_path=ens_out,
        batch_size=8,
        encode_workers=1,
        allie_weight=0.55,
        runner=_mock_runner,
    )
    ens_data = torch.load(ens_out, map_location="cpu", weights_only=True)
    assert int(ens_data["has_teacher_policy"].sum()) == len(positions) - 1
    assert int(ens_data["has_teacher_wdl"].sum()) == len(positions)
    assert int(ens_data["has_teacher_think"].sum()) == len(positions) - 1
    assert int(ens_data["teacher_move_idxs"].min()) >= 0

    human_out = tmp_path / "human_t79.pt"
    enrich_cache_with_temporal(
        parquet_path=human_pq,
        in_cache_path=None,
        out_cache_path=human_out,
        batch_size=8,
        encode_workers=1,
        runner=_mock_runner,
    )
    hum_data = torch.load(human_out, map_location="cpu", weights_only=True)
    assert int(hum_data["has_teacher_policy"].sum()) == len(positions) - 1
    assert int(hum_data["has_teacher_think"].sum()) == len(positions) - 1
    assert int(hum_data["teacher_move_idxs"].min()) >= 0


def test_build_sys1_config_overrides(tmp_path: Path) -> None:
    from ponder.train.train_sys1 import TrainSys1Config, build_arg_parser, build_sys1_config

    parser = build_arg_parser()
    ns = parser.parse_args(
        [
            "--arm",
            "looped_gab",
            "--out-dir",
            str(tmp_path / "out"),
            "--d-model",
            "768",
            "--n-heads",
            "12",
            "--n-layers",
            "5",
            "--n-loops",
            "3",
            "--d-ff",
            "2048",
            "--policy-head-dim",
            "192",
        ]
    )
    cfg = build_sys1_config(
        TrainSys1Config(
            arm=ns.arm,
            out_dir=ns.out_dir,
            d_model=ns.d_model,
            n_heads=ns.n_heads,
            n_layers=ns.n_layers,
            n_loops=ns.n_loops,
            d_ff=ns.d_ff,
            policy_head_dim=ns.policy_head_dim,
        )
    )
    assert (cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.n_loops, cfg.d_ff, cfg.policy_head_dim) == (
        768,
        12,
        5,
        3,
        2048,
        192,
    )


def test_load_encoded_caches_contiguous_matches_torch_cat(tmp_path: Path) -> None:
    from ponder.train.train_sys1 import load_encoded_caches_contiguous

    rng = torch.Generator().manual_seed(17)
    shards: list[dict[str, torch.Tensor]] = []
    paths: list[Path] = []
    for i, n in enumerate((3, 7, 5)):
        d = {
            "board_feats": torch.randn((n, 64, 18), generator=rng, dtype=torch.float16),
            "temporal_feats": torch.randn((n, 24), generator=rng, dtype=torch.float16),
            "target_move_idx": torch.randint(0, 100, (n,), generator=rng, dtype=torch.int16),
            "has_teacher_policy": torch.randint(0, 2, (n,), generator=rng, dtype=torch.bool),
        }
        shards.append(d)
        p = tmp_path / f"s_{i}.pt"
        torch.save(d, p)
        paths.append(p)

    merged = load_encoded_caches_contiguous(paths)
    for k in shards[0]:
        expected = torch.cat([s[k] for s in shards], dim=0)
        assert merged[k].shape == expected.shape
        assert merged[k].dtype == expected.dtype
        assert torch.equal(merged[k], expected)

