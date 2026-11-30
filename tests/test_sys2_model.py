from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ponder.eval.forensics import MOVE_CLASSES
from ponder.models.sys2.hpd_proj import (
    HPD_FEAT_DIM,
    HpdInfoProjector,
    HpdSample,
    _objective_and_grad,
    _pack_samples,
    build_hpd_features,
)
from ponder.models.sys2.reranker import (
    CAND_FEAT_DIM,
    CAND_STATIC_DIM,
    CTX_FEAT_DIM,
    CTX_HORIZON_OFFSET,
    MAX_CANDIDATES,
    STYLE_DIM,
    PonderSys2Reranker,
    Sys2RerankerConfig,
    bounded_think_time,
)
from ponder.train.train_sys2 import (
    TrainSys2Config,
    apply_horizon_dropout,
    drop_horizons,
    load_sys2_shards,
    split_by_game_id,
    train_sys2,
)


def _random_batch(
    batch_size: int = 4,
    n_cands: int = MAX_CANDIDATES,
    *,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    cand_feats = torch.randn((batch_size, n_cands, CAND_FEAT_DIM), generator=g)
    ctx_feats = torch.randn((batch_size, CTX_FEAT_DIM), generator=g)
    style_vec = torch.randn((batch_size, STYLE_DIM), generator=g)

    cand_mask = torch.zeros((batch_size, n_cands), dtype=torch.bool)
    prior_probs = torch.zeros((batch_size, n_cands), dtype=torch.float32)
    for b in range(batch_size):
        k = int(torch.randint(3, n_cands + 1, (1,), generator=g).item())
        cand_mask[b, :k] = True
        raw = torch.rand((k,), generator=g) + 0.05
        prior_probs[b, :k] = raw / raw.sum()

    raw_wdl = torch.rand((batch_size, 3), generator=g) + 0.05
    prior_wdl = raw_wdl / raw_wdl.sum(dim=-1, keepdim=True)
    return cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl


def _make_hpd_cohort_samples(
    n_samples: int,
    *,
    rng: np.random.Generator,
    true_theta: np.ndarray,
    elo_band: str,
    speed_group: str,
) -> list[HpdSample]:
    """Generate positions where human choices follow an exponential tilt of base prior q."""
    class_wp = {
        "best": 0.0,
        "excellent": 0.012,
        "good": 0.035,
        "inaccuracy": 0.075,
        "mistake": 0.15,
        "blunder": 0.35,
    }
    class_cpl = {
        "best": 0.0,
        "excellent": 18.0,
        "good": 45.0,
        "inaccuracy": 95.0,
        "mistake": 210.0,
        "blunder": 580.0,
    }
    samples: list[HpdSample] = []
    for i in range(n_samples):
        k = int(rng.integers(8, 16))
        ucis = tuple(f"m{idx:02d}" for idx in range(k))

        # Assign a realistic mix of move classes across the legal candidates.
        cls_list = ["best"]
        pool = ("excellent", "good", "inaccuracy", "mistake", "blunder")
        cls_weights = np.array([0.20, 0.22, 0.20, 0.18, 0.20], dtype=np.float64)
        cls_list.extend(rng.choice(pool, size=k - 1, p=cls_weights).tolist())

        move_classes: dict[str, str] = {}
        wp_drops: dict[str, float] = {}
        cpls: dict[str, float] = {}
        piece_drops: dict[str, bool] = {}

        base_logits = np.empty(k, dtype=np.float64)
        for j, (uci, cls) in enumerate(zip(ucis, cls_list, strict=True)):
            move_classes[uci] = cls
            jitter = float(rng.uniform(0.8, 1.2))
            wp_drops[uci] = class_wp[cls] * jitter
            cpls[uci] = class_cpl[cls] * jitter
            is_drop = cls == "blunder" and bool(rng.random() < 0.45)
            piece_drops[uci] = is_drop
            # Base prior q over-concentrates on best/excellent moves and under-predicts blunders.
            base_logits[j] = 1.6 - 5.5 * wp_drops[uci] + float(rng.normal(0.0, 0.45))

        base_logits -= base_logits.max()
        q = np.exp(base_logits)
        q /= q.sum()

        phi = build_hpd_features(ucis, q, move_classes, wp_drops, cpls, piece_drops)
        human_logits = np.log(np.maximum(q, 1e-12)) + phi @ true_theta
        human_logits -= human_logits.max()
        p_true = np.exp(human_logits)
        p_true /= p_true.sum()
        target_idx = int(rng.choice(k, p=p_true))

        samples.append(
            HpdSample(
                move_ucis=ucis,
                prior_probs=q,
                features=phi,
                target_idx=target_idx,
                elo_band=elo_band,
                speed_group=speed_group,
            )
        )
    return samples


def test_reranker_parameter_budget() -> None:
    model = PonderSys2Reranker()
    n_params = model.count_parameters()
    assert 1_500_000 <= n_params <= 2_500_000
    assert model.count_parameters(trainable_only=True) == n_params


def test_reranker_exact_zero_init_identity() -> None:
    model = PonderSys2Reranker().eval()
    cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl = _random_batch()

    with torch.no_grad():
        out = model(
            cand_feats=cand_feats,
            cand_mask=cand_mask,
            prior_probs=prior_probs,
            ctx_feats=ctx_feats,
            style_vec=style_vec,
            prior_wdl=prior_wdl,
        )
        out_default_style = model(
            cand_feats=cand_feats,
            cand_mask=cand_mask,
            prior_probs=prior_probs,
            ctx_feats=ctx_feats,
            style_vec=None,
            prior_wdl=None,
        )

    assert torch.equal(out.delta_logits, torch.zeros_like(out.delta_logits))
    assert torch.equal(out.wdl_delta, torch.zeros_like(out.wdl_delta))
    assert torch.equal(out.log_scale, torch.zeros_like(out.log_scale))
    assert torch.equal(out.budget_frac_logit, torch.zeros_like(out.budget_frac_logit))

    assert torch.allclose(out.probs, prior_probs, atol=1e-6)
    assert torch.all(out.logits[~cand_mask] == -1e9)
    assert torch.all(out.probs[~cand_mask] == 0.0)
    assert torch.allclose(out.wdl_probs, prior_wdl, atol=1e-5)
    assert torch.allclose(out_default_style.probs, prior_probs, atol=1e-6)
    assert torch.allclose(
        out_default_style.wdl_probs,
        torch.full_like(out_default_style.wdl_probs, 1.0 / 3.0),
        atol=1e-6,
    )


def test_reranker_exact_permutation_invariance() -> None:
    torch.manual_seed(42)
    model = PonderSys2Reranker().eval()
    # Non-zero head weights verify the transformer trunk itself has zero order dependence.
    with torch.no_grad():
        for head in (model.delta_logit_head, model.wdl_delta_head, model.think_scale_head):
            head.weight.normal_(0.0, 0.2)
            head.bias.normal_(0.0, 0.1)

    cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl = _random_batch(
        batch_size=3, n_cands=12, seed=99
    )

    # Interleave valid and padded candidates under distinct per-row permutations.
    perms = torch.stack([torch.randperm(12) for _ in range(3)], dim=0)
    batch_idx = torch.arange(3).unsqueeze(1)

    cand_feats_p = cand_feats[batch_idx, perms]
    cand_mask_p = cand_mask[batch_idx, perms]
    prior_probs_p = prior_probs[batch_idx, perms]

    with torch.no_grad():
        base = model(cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl)
        perm = model(cand_feats_p, cand_mask_p, prior_probs_p, ctx_feats, style_vec, prior_wdl)

    assert torch.allclose(perm.delta_logits, base.delta_logits[batch_idx, perms], atol=1e-5)
    assert torch.allclose(perm.logits, base.logits[batch_idx, perms], atol=1e-5)
    assert torch.allclose(perm.probs, base.probs[batch_idx, perms], atol=1e-5)
    assert torch.allclose(perm.wdl_logits, base.wdl_logits, atol=1e-5)
    assert torch.allclose(perm.log_scale, base.log_scale, atol=1e-5)
    assert torch.allclose(perm.budget_frac_logit, base.budget_frac_logit, atol=1e-5)


def test_bounded_think_time_survival_and_parity() -> None:
    # No-increment games must never exceed 0.35 * clock, and flag pressure caps near 0.1s.
    for clk in (0.2, 0.5, 1.5, 3.0, 6.0, 12.0, 30.0, 300.0):
        spent = bounded_think_time(500.0, 3.0, 10.0, clk, 0.0)
        assert 0.0 <= spent <= 0.35 * clk + 1e-12
        if clk <= 3.0:
            assert spent <= 0.1 + 1e-12

    # Increment games may use increment while still staying bounded.
    inc_spent = bounded_think_time(20.0, 0.0, 2.0, 2.0, 10.0)
    assert 2.0 < inc_spent <= 2.0 + 9.0

    # Tensor path matches scalar path identically.
    preds = torch.tensor([5.0, 500.0, 20.0, 1.0])
    scales = torch.tensor([0.2, 3.0, 0.0, -0.5])
    fracs = torch.tensor([0.0, 10.0, 2.0, -1.0])
    clocks = torch.tensor([60.0, 2.0, 2.0, 0.2])
    incs = torch.tensor([0.0, 0.0, 10.0, 0.0])

    t_out = bounded_think_time(preds, scales, fracs, clocks, incs)
    for i in range(4):
        s_out = bounded_think_time(
            float(preds[i]),
            float(scales[i]),
            float(fracs[i]),
            float(clocks[i]),
            float(incs[i]),
        )
        assert math.isclose(float(t_out[i]), s_out, rel_tol=1e-5, abs_tol=1e-6)


def test_zero_search_fallback_and_horizon_dropout() -> None:
    cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl = _random_batch(
        batch_size=32, n_cands=MAX_CANDIDATES, seed=7
    )
    cand_feats = cand_feats.abs() + 0.5
    ctx_feats = ctx_feats.abs() + 0.5
    ctx_feats[:, CTX_HORIZON_OFFSET:] = 1.0

    c0, x0 = drop_horizons(cand_feats, ctx_feats, keep_horizons=0)
    assert torch.equal(c0[:, :, :CAND_STATIC_DIM], cand_feats[:, :, :CAND_STATIC_DIM])
    assert torch.all(c0[:, :, CAND_STATIC_DIM:] == 0.0)
    assert torch.equal(x0[:, :CTX_HORIZON_OFFSET], ctx_feats[:, :CTX_HORIZON_OFFSET])
    assert torch.all(x0[:, CTX_HORIZON_OFFSET:] == 0.0)

    c2, x2 = drop_horizons(cand_feats, ctx_feats, keep_horizons=2)
    assert torch.all(c2[:, :, CAND_STATIC_DIM : CAND_STATIC_DIM + 8] > 0.0)
    assert torch.all(c2[:, :, CAND_STATIC_DIM + 8 : 32] == 0.0)
    assert torch.all(c2[:, :, 33:35] == 0.0)
    assert torch.all(x2[:, CTX_HORIZON_OFFSET : CTX_HORIZON_OFFSET + 2] > 0.0)
    assert torch.all(x2[:, CTX_HORIZON_OFFSET + 2 :] == 0.0)

    from ponder.models.sys2.features import apply_horizon_mask

    for keep_k in (0, 1, 2, 3):
        cf_pt, xf_pt = drop_horizons(cand_feats, ctx_feats, keep_horizons=keep_k)
        keep_tuple = tuple(i < keep_k for i in range(4))
        cf_np, xf_np = apply_horizon_mask(cand_feats.numpy(), ctx_feats.numpy(), keep_tuple)
        assert np.allclose(cf_pt.numpy(), cf_np, atol=1e-6)
        assert np.allclose(xf_pt.numpy(), xf_np, atol=1e-6)

    gen = torch.Generator().manual_seed(123)
    cd, xd = apply_horizon_dropout(cand_feats, ctx_feats, drop_prob=1.0, generator=gen)
    assert torch.equal(cd[:, :, :CAND_STATIC_DIM], cand_feats[:, :, :CAND_STATIC_DIM])
    assert torch.equal(xd[:, :CTX_HORIZON_OFFSET], ctx_feats[:, :CTX_HORIZON_OFFSET])
    # All 4 truncation levels should appear across 32 forced-dropout rows.
    kept_counts = (xd[:, CTX_HORIZON_OFFSET:] > 0.0).sum(dim=1).tolist()
    assert set(kept_counts) == {0, 1, 2, 3}

    model = PonderSys2Reranker().eval()
    with torch.no_grad():
        out = model(c0, cand_mask, prior_probs, x0, style_vec, prior_wdl)
    assert torch.isfinite(out.logits[cand_mask]).all()
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(32), atol=1e-5)


def test_checkpoint_roundtrip_and_onnx_export(tmp_path: Path) -> None:
    model = PonderSys2Reranker(Sys2RerankerConfig(d_model=192, n_heads=6, n_layers=4, d_ff=768))
    with torch.no_grad():
        model.delta_logit_head.weight.fill_(0.05)

    ckpt_path = tmp_path / "sys2_ckpt.pt"
    model.save_checkpoint(ckpt_path, metadata={"epoch": 3, "note": "unit-test"})
    loaded = PonderSys2Reranker.load_checkpoint(ckpt_path)
    assert loaded.config == model.config
    assert loaded.metadata == {"epoch": 3, "note": "unit-test"}

    batch = _random_batch(batch_size=2, n_cands=10, seed=11)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        o1 = model(*batch)
        o2 = loaded(*batch)
    assert torch.allclose(o1.logits, o2.logits, atol=1e-6)
    assert torch.allclose(o1.wdl_probs, o2.wdl_probs, atol=1e-6)

    # Verify export_onnx works when onnx is installed; skip gracefully if optional dep is absent.
    try:
        import onnx  # noqa: F401
    except ImportError:
        onnx_available = False
    else:
        onnx_available = True
    if onnx_available:
        onnx_path = model.export_onnx(tmp_path / "sys2.onnx")
        assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_hpd_analytical_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(7)
    true_theta = np.array([-0.4, -0.1, 0.1, 0.3, 0.5, 0.8, 0.4, 0.2, 0.15, -0.2], dtype=np.float64)
    samples = _make_hpd_cohort_samples(
        40, rng=rng, true_theta=true_theta, elo_band="1400_1600", speed_group="rapid"
    )
    _, log_q_pad, phi_pad, valid, targets = _pack_samples(samples)
    phi_target = phi_pad[np.arange(len(samples)), targets, :]

    probe = np.array([0.12, -0.05, 0.08, -0.11, 0.21, 0.33, -0.07, 0.14, -0.09, 0.06])
    eps = 1e-6

    for w_hpd in (0.0, 12.0):
        _, grad_analytic = _objective_and_grad(
            probe,
            log_q_pad,
            phi_pad,
            valid,
            targets,
            phi_target,
            l2_reg=1e-2,
            w_hpd=w_hpd,
            alpha=0.80,
            hpd_tau=0.05,
        )
        grad_fd = np.zeros(HPD_FEAT_DIM, dtype=np.float64)
        for d in range(HPD_FEAT_DIM):
            step = np.zeros(HPD_FEAT_DIM, dtype=np.float64)
            step[d] = eps
            f_plus, _ = _objective_and_grad(
                probe + step,
                log_q_pad,
                phi_pad,
                valid,
                targets,
                phi_target,
                l2_reg=1e-2,
                w_hpd=w_hpd,
                alpha=0.80,
                hpd_tau=0.05,
            )
            f_minus, _ = _objective_and_grad(
                probe - step,
                log_q_pad,
                phi_pad,
                valid,
                targets,
                phi_target,
                l2_reg=1e-2,
                w_hpd=w_hpd,
                alpha=0.80,
                hpd_tau=0.05,
            )
            grad_fd[d] = (f_plus - f_minus) / (2.0 * eps)

        assert np.allclose(grad_analytic, grad_fd, atol=1e-5, rtol=1e-4)


def test_hpd_projector_reduces_class_l1_preserves_mhpd_and_nll_heldout(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    # Cohort A: weaker rapid players who blunder more and drop pieces more than base prior q.
    theta_a = np.array([-0.6, -0.2, 0.15, 0.45, 0.85, 1.35, 0.70, 0.30, 0.25, -0.30])
    # Cohort B: stronger blitz players with sharper prior and fewer blunders.
    theta_b = np.array([0.35, 0.15, -0.05, -0.25, -0.45, -0.70, -0.30, -0.15, -0.10, 0.20])

    train_a = _make_hpd_cohort_samples(
        400, rng=rng, true_theta=theta_a, elo_band="1200_1400", speed_group="rapid"
    )
    train_b = _make_hpd_cohort_samples(
        400, rng=rng, true_theta=theta_b, elo_band="2000_2200", speed_group="blitz"
    )
    val_a = _make_hpd_cohort_samples(
        300, rng=rng, true_theta=theta_a, elo_band="1200_1400", speed_group="rapid"
    )
    val_b = _make_hpd_cohort_samples(
        300, rng=rng, true_theta=theta_b, elo_band="2000_2200", speed_group="blitz"
    )

    proj = HpdInfoProjector(alpha=0.80, l2_reg=2e-3, w_hpd=15.0, min_cohort_samples=100)
    fit_report = proj.fit(train_a + train_b)
    assert "global" in fit_report
    assert "1200_1400|rapid" in fit_report
    assert "2000_2200|blitz" in fit_report

    # Cohort lookup falls back to global_theta on unseen cohorts.
    assert np.array_equal(proj.get_theta("1800_2000", "bullet"), proj.global_theta)
    assert not np.array_equal(proj.get_theta("1200_1400", "rapid"), proj.global_theta)

    # Evaluate on held-out split for both cohorts combined and individually.
    val_metrics_a = proj.evaluate(val_a)
    val_metrics_b = proj.evaluate(val_b)
    val_metrics_all = proj.evaluate(val_a + val_b)

    assert val_metrics_a.class_l1_before > 15.0
    assert val_metrics_a.class_l1_after < 0.45 * val_metrics_a.class_l1_before
    assert abs(val_metrics_a.mhpd_after_pp) < 4.0
    assert val_metrics_a.nll_after <= val_metrics_a.nll_before

    assert val_metrics_b.class_l1_after < val_metrics_b.class_l1_before
    assert abs(val_metrics_b.mhpd_after_pp) < 4.0
    assert val_metrics_b.nll_after <= val_metrics_b.nll_before

    assert val_metrics_all.class_l1_after < 0.50 * val_metrics_all.class_l1_before
    assert abs(val_metrics_all.mhpd_after_pp) < 3.5
    assert val_metrics_all.nll_after <= val_metrics_all.nll_before

    # Verify JSON persistence roundtrip reproduces identical probabilities.
    json_path = tmp_path / "hpd_proj.json"
    proj.save_json(json_path)
    reloaded = HpdInfoProjector.load_json(json_path)

    probe = val_a[0]
    p1 = proj.project_probs(
        probe.move_ucis,
        probe.prior_probs,
        probe.features,
        elo_band=probe.elo_band,
        speed_group=probe.speed_group,
    )
    p2 = reloaded.project_probs(
        probe.move_ucis,
        probe.prior_probs,
        probe.features,
        elo_band=probe.elo_band,
        speed_group=probe.speed_group,
    )
    assert p1.keys() == p2.keys()
    for mv in p1:
        assert math.isclose(p1[mv], p2[mv], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(sum(p1.values()), 1.0, abs_tol=1e-9)


def test_train_sys2_end_to_end_with_game_split_and_horizon_dropout(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    rows = []
    n_games = 12
    rows_per_game = 10

    for g in range(n_games):
        gid = f"game_{g:03d}"
        for _ in range(rows_per_game):
            k = int(rng.integers(5, 11))
            cand_feats = rng.normal(0.0, 0.3, size=(k, CAND_FEAT_DIM)).astype(np.float32)
            ctx_feats = rng.normal(0.0, 0.3, size=(CTX_FEAT_DIM,)).astype(np.float32)
            ctx_feats[CTX_HORIZON_OFFSET:] = 1.0

            prior = rng.uniform(0.05, 1.0, size=(k,)).astype(np.float32)
            prior /= prior.sum()

            # Embed a clean signal in static feature 0 and horizon feature 16 so reranker learns.
            target_idx = int(rng.integers(0, k))
            cand_feats[target_idx, 0] += 2.2
            cand_feats[target_idx, CAND_STATIC_DIM] += 1.5

            rows.append(
                {
                    "game_id": gid,
                    "cand_feats": cand_feats.tolist(),
                    "prior_probs": prior.tolist(),
                    "ctx_feats": ctx_feats.tolist(),
                    "target_idx": target_idx,
                    "prior_wdl": [0.4, 0.2, 0.4],
                    "mover_outcome": 1 if g % 2 == 0 else -1,
                    "pred_think_s": 4.0,
                    "target_think_s": 2.5,
                    "self_clock_before": 120.0,
                    "tc_inc": 0,
                }
            )

    shard_path = tmp_path / "sys2_shard_000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard_path)

    ds = load_sys2_shards([shard_path])
    assert len(ds) == n_games * rows_per_game

    train_idx, val_idx = split_by_game_id(ds.game_ids, val_frac=0.25, seed=5)
    assert not ({ds.game_ids[i] for i in train_idx} & {ds.game_ids[i] for i in val_idx})

    out_dir = tmp_path / "run"
    report = train_sys2(
        ds,
        out_dir,
        model_cfg=Sys2RerankerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0),
        train_cfg=TrainSys2Config(
            epochs=4,
            batch_size=32,
            lr=3e-3,
            horizon_drop_prob=0.25,
            val_frac=0.25,
            seed=5,
            device="cpu",
        ),
    )

    assert Path(report["best_checkpoint"]).exists()
    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["n_train_games"] + metrics_json["n_val_games"] == n_games
    assert len(metrics_json["history"]) == 4
    # Validation move NLL should improve meaningfully over epoch 1 / uniform baseline.
    assert metrics_json["history"][-1]["val"]["move_nll"] < metrics_json["history"][0]["val"]["move_nll"]

    loaded = PonderSys2Reranker.load_checkpoint(report["best_checkpoint"]).eval()
    sample = ds[val_idx[0]]
    c0, x0 = drop_horizons(
        sample["cand_feats"].unsqueeze(0),
        sample["ctx_feats"].unsqueeze(0),
        keep_horizons=0,
    )
    with torch.no_grad():
        out_zero = loaded(
            c0,
            sample["cand_mask"].unsqueeze(0),
            sample["prior_probs"].unsqueeze(0),
            x0,
            sample["style_vec"].unsqueeze(0),
            sample["prior_wdl"].unsqueeze(0),
        )
    assert torch.isfinite(out_zero.probs).all()
    assert math.isclose(float(out_zero.probs.sum()), 1.0, abs_tol=1e-5)
