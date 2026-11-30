from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ponder.export.onnx_quant import (
    format_quant_markdown,
    quantize_state_dict_fp8_e4m3,
    quantize_state_dict_w4a16,
    verify_bundle_budget,
)
from ponder.models.sys1.arch import PonderSys1Model, Sys1Config
from ponder.schema import EvalPosition


def _sample_positions() -> list[EvalPosition]:
    return [
        EvalPosition(
            game_id="qtest1",
            source="lichess",
            month="2026-09",
            speed="rapid_10_0",
            time_control="600+0",
            initial_time_s=600.0,
            increment_s=0.0,
            ply=12,
            fen="r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            moves_prefix=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"),
            side_to_move="w",
            self_elo=1850,
            opp_elo=1840,
            self_clock_before=540.0,
            opp_clock_before=550.0,
            think_time_s=5.0,
            think_band="4_7s",
            clock_bucket="gt_50",
            target_move="d2d3",
            target_resign=False,
            outcome_for_mover=1.0,
            is_verified_human=True,
        ),
        EvalPosition(
            game_id="qtest2",
            source="lichess",
            month="2026-09",
            speed="blitz",
            time_control="180+2",
            initial_time_s=180.0,
            increment_s=2.0,
            ply=15,
            fen="rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 1 4",
            moves_prefix=("d2d4", "d7d5", "c2c4", "c7c6", "b1c3", "g8f6"),
            side_to_move="b",
            self_elo=2100,
            opp_elo=2090,
            self_clock_before=150.0,
            opp_clock_before=148.0,
            think_time_s=2.5,
            think_band="2_4s",
            clock_bucket="gt_50",
            target_move="e7e6",
            target_resign=False,
            outcome_for_mover=0.5,
            is_verified_human=True,
        ),
    ]


def _tiny_model(arm: str = "history_gab") -> PonderSys1Model:
    cfg = Sys1Config(
        arm=arm,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        policy_head_dim=32,
        n_loops=2 if arm == "looped_gab" else 1,
    )
    torch.manual_seed(7)
    return PonderSys1Model(cfg).eval()


def test_fp8_and_w4a16_weight_quantizers_reduce_footprint_and_stay_close() -> None:
    model = _tiny_model("fixed_gab")
    sd = model.state_dict()
    fp32_mb = sum(t.numel() * t.element_size() for t in sd.values()) / (1024.0 * 1024.0)

    fp8_sd, fp8_mb = quantize_state_dict_fp8_e4m3(sd)
    w4_sd, w4_mb = quantize_state_dict_w4a16(sd, group_size=64)

    assert fp8_mb < fp32_mb
    assert w4_mb < fp8_mb
    for name, orig in sd.items():
        if orig.ndim >= 2 and orig.numel() >= 1024:
            fp8_err = float((orig - fp8_sd[name]).abs().max())
            w4_err = float((orig - w4_sd[name]).abs().max())
            assert fp8_err < 0.05
            assert w4_err < 0.08


def test_verify_bundle_budget_checks_ceiling(tmp_path: Path) -> None:
    s1 = tmp_path / "sys1.onnx"
    s2 = tmp_path / "sys2.onnx"
    s1.write_bytes(b"\x00" * (24 * 1024 * 1024))
    s2.write_bytes(b"\x00" * (512 * 1024))

    rep = verify_bundle_budget(s1, s2, sf_wasm_mb=1.2, max_bundle_mb=30.0)
    assert rep.within_budget is True
    assert rep.total_with_sf_mb < 26.0

    rep_tight = verify_bundle_budget(s1, s2, sf_wasm_mb=1.2, max_bundle_mb=20.0)
    assert rep_tight.within_budget is False


def test_onnx_quantization_suite_roundtrip_if_ort_installed(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from ponder.export.onnx_quant import benchmark_quantization_suite

    model = _tiny_model("history_gab")
    positions = _sample_positions()
    results = benchmark_quantization_suite(
        model,
        positions,
        tmp_path / "quant",
        variants=("fp32", "fp16", "int8", "fp8", "w4a16"),
        batch_size=2,
        latency_iters=3,
    )
    by_var = {r.variant: r for r in results}
    assert by_var["fp32"].policy_max_abs_diff < 1e-4
    assert by_var["fp16"].file_size_mb < by_var["fp32"].file_size_mb
    assert by_var["int8"].file_size_mb < by_var["fp32"].file_size_mb
    assert by_var["w4a16"].effective_weight_mb < by_var["fp32"].file_size_mb
    md = format_quant_markdown(results)
    assert "| fp32 |" in md and "| w4a16 |" in md
