from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.common import (
    default_device,
    ensure_stockfish19,
    gpu_info,
    peak_vram_mb,
    read_hf_token,
    reset_peak_vram,
)
from colab.phase1_gauntlet import gauntlet_result_to_pgn
from ponder.eval.adapters.base import available_adapters, load_adapter
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.eval.gauntlet import (
    GauntletGameResult,
    HumanPaceClock,
    StockfishOpponent,
    estimate_elo,
    load_gauntlet_config,
    run_gauntlet,
)
from ponder.models.sys2.features import HORIZONS
from ponder.models.sys2.hpd_proj import HpdInfoProjector
from ponder.models.sys2.reranker import PonderSys2Reranker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run live clock-aware SF19 gauntlet for System-1 + PonderSys2 (+ HPD).")
    p.add_argument("--base-model", required=True, choices=[*available_adapters(), "onnx_sys1"])
    p.add_argument("--base-checkpoint", type=Path, default=None)
    p.add_argument("--base-onnx", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional PonderSys2 reranker checkpoint")
    p.add_argument("--hpd-json", type=Path, default=None)
    p.add_argument("--keep-horizons", default="1,1,1,0", help="4 comma-separated 0/1 flags for (160,1600,16000,60000)")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase1_eval.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--model-elo", type=int, default=1800)
    p.add_argument("--games-per-rung", type=int, default=2)
    p.add_argument("--time-controls", default="blitz_3_2,rapid_10_0")
    p.add_argument("--rungs", default="elo_1320,elo_1500,elo_1700,elo_1900,elo_2100,elo_2300")
    p.add_argument("--stockfish", type=Path, default=None)
    p.add_argument("--sf-threads", type=int, default=2)
    p.add_argument("--sf-hash-mb", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sf_path = args.stockfish or ensure_stockfish19()
    device = args.device or default_device()
    hw = gpu_info()

    all_rungs, all_tcs, nodes_per_move = load_gauntlet_config(args.config)
    wanted_rungs = {r.strip() for r in args.rungs.split(",") if r.strip()}
    wanted_tcs = {t.strip() for t in args.time_controls.split(",") if t.strip()}
    rungs = tuple(r for r in all_rungs if r.name in wanted_rungs)
    tcs = tuple(t for t in all_tcs if t.name in wanted_tcs)
    keep_flags = tuple(bool(int(x.strip())) for x in args.keep_horizons.split(","))
    if len(keep_flags) != len(HORIZONS):
        raise ValueError(f"--keep-horizons must have {len(HORIZONS)} flags, got {keep_flags}")

    hf_token = read_hf_token()
    reset_peak_vram()
    if args.base_model == "onnx_sys1":
        if args.base_onnx is None:
            raise ValueError("--base-onnx is required when --base-model=onnx_sys1")
        from ponder.export.onnx_quant import OnnxSys1Adapter

        base = OnnxSys1Adapter(args.base_onnx, name=args.label)
    else:
        adapter_kwargs: dict[str, Any] = {}
        if args.base_model.startswith(("allie_", "maia3_", "temporal_", "otter")) and hf_token:
            adapter_kwargs["token"] = hf_token
        if args.base_model == "ponder_sys1":
            if args.base_checkpoint is None:
                raise ValueError("--base-checkpoint is required when --base-model=ponder_sys1")
            adapter_kwargs["checkpoint"] = args.base_checkpoint
        base = load_adapter(args.base_model, device=device, **adapter_kwargs)

    hpd = HpdInfoProjector.load_json(args.hpd_json) if args.hpd_json is not None else None
    if args.checkpoint is not None:
        reranker = PonderSys2Reranker.load_checkpoint(args.checkpoint, map_location=device)
        adapter: Any = Sys2RerankedAdapter(
            base,
            reranker,
            stockfish_path=sf_path if any(keep_flags) else None,
            horizons=HORIZONS,
            keep_horizons=keep_flags,
            hpd_projector=hpd,
            device=device,
            name=args.label,
        )
    else:
        adapter = base

    opp_clock = HumanPaceClock()
    pgn_chunks: list[str] = []
    all_games: list[GauntletGameResult] = []
    per_tc_summary: dict[str, Any] = {}
    t0 = time.perf_counter()

    try:
        with StockfishOpponent(sf_path, threads=args.sf_threads, hash_mb=args.sf_hash_mb) as opponent:
            for tc_idx, tc in enumerate(tcs):
                tc_games = run_gauntlet(
                    adapter,
                    opponent,
                    rungs,
                    tc,
                    games_per_rung=args.games_per_rung,
                    model_elo=args.model_elo,
                    opp_clock_policy=opp_clock,
                    sample_moves=True,
                    seed=args.seed + tc_idx * 10000,
                )
                all_games.extend(tc_games)
                for res in tc_games:
                    pgn_chunks.append(
                        gauntlet_result_to_pgn(
                            res,
                            model_name=adapter.name,
                            model_elo=args.model_elo,
                            tc=tc,
                        )
                    )
                rated = [g for g in tc_games if g.rung_elo is not None]
                elo_dict = estimate_elo(rated, seed=args.seed).to_dict() if rated else None
                per_tc_summary[tc.name] = {
                    "n_games": len(tc_games),
                    "total_score": sum(g.model_score for g in tc_games),
                    "flag_losses": sum(
                        1 for g in tc_games if g.termination == "time_forfeit" and g.model_score == 0.0
                    ),
                    "rated_elo_estimate": elo_dict,
                }
                print(
                    f"[phase2_gauntlet] {args.label} tc={tc.name} games={len(tc_games)} "
                    f"score={per_tc_summary[tc.name]['total_score']:.1f} flags={per_tc_summary[tc.name]['flag_losses']}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()

    elapsed_s = time.perf_counter() - t0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = args.output_dir / f"{args.label}_gauntlet.pgn"
    pgn_path.write_text("\n\n".join(pgn_chunks) + ("\n" if pgn_chunks else ""), encoding="utf-8")
    all_rated = [g for g in all_games if g.rung_elo is not None]
    overall_elo = estimate_elo(all_rated, seed=args.seed).to_dict() if all_rated else None
    summary = {
        "label": args.label,
        "base_model": args.base_model,
        "keep_horizons": list(keep_flags),
        "use_hpd": hpd is not None,
        "model_elo": args.model_elo,
        "nodes_per_move": nodes_per_move,
        "n_games": len(all_games),
        "elapsed_s": round(elapsed_s, 3),
        "peak_vram_mb": peak_vram_mb(),
        "gpu": hw,
        "overall_rated_elo_estimate": overall_elo,
        "by_time_control": per_tc_summary,
    }
    summary_path = args.output_dir / f"{args.label}_gauntlet_summary.json"
    text = json.dumps(summary, indent=2, sort_keys=True)
    summary_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
