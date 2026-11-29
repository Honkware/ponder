from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.common import (
    default_device,
    ensure_stockfish19,
    gpu_info,
    install_model_deps,
    peak_vram_mb,
    read_hf_token,
    reset_peak_vram,
)
from ponder.eval.adapters.base import available_adapters, load_adapter
from ponder.eval.gauntlet import (
    GauntletGameResult,
    HumanPaceClock,
    StockfishOpponent,
    TimeControl,
    estimate_elo,
    load_gauntlet_config,
    run_gauntlet,
)


def _format_clk(seconds: float) -> str:
    secs = max(0.0, float(seconds))
    hours = int(secs // 3600)
    rem = secs - 3600 * hours
    mins = int(rem // 60)
    sec_f = rem - 60 * mins
    return f"{hours}:{mins:02d}:{sec_f:05.2f}"


def gauntlet_result_to_pgn(
    result: GauntletGameResult,
    *,
    model_name: str,
    model_elo: int,
    tc: TimeControl,
) -> str:
    """Render one GauntletGameResult as a PGN string with %clk comments."""
    game = chess.pgn.Game()
    game.headers["Event"] = f"Ponder Phase 1 Gauntlet ({tc.name})"
    game.headers["Site"] = "Colab"
    game.headers["Round"] = result.game_id
    opp_label = f"Stockfish19_{result.rung}"
    if result.model_color == "white":
        game.headers["White"] = model_name
        game.headers["Black"] = opp_label
        game.headers["WhiteElo"] = str(model_elo)
        if result.rung_elo is not None:
            game.headers["BlackElo"] = str(int(round(result.rung_elo)))
    else:
        game.headers["White"] = opp_label
        game.headers["Black"] = model_name
        game.headers["BlackElo"] = str(model_elo)
        if result.rung_elo is not None:
            game.headers["WhiteElo"] = str(int(round(result.rung_elo)))
    game.headers["Result"] = result.result
    game.headers["TimeControl"] = f"{tc.base}+{tc.inc}"
    game.headers["Termination"] = result.termination

    board = chess.Board()
    node: chess.pgn.GameNode = game
    for idx, uci in enumerate(result.moves):
        mv = chess.Move.from_uci(uci)
        board.push(mv)
        node = node.add_variation(mv)
        if idx < len(result.clocks_after):
            node.comment = f"[%clk {_format_clk(result.clocks_after[idx])}]"

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the clock-aware Stockfish 19 gauntlet for a baseline model on Colab."
    )
    parser.add_argument("--model", required=True, choices=available_adapters())
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase1_eval.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-elo", type=int, default=1800)
    parser.add_argument("--games-per-rung", type=int, default=2)
    parser.add_argument("--time-controls", type=str, default=None, help="Comma-separated TC names")
    parser.add_argument("--rungs", type=str, default=None, help="Comma-separated rung names")
    parser.add_argument("--sample-moves", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resign-threshold", type=float, default=None)
    parser.add_argument("--stockfish", type=Path, default=None, help="Path to Stockfish 19 binary")
    parser.add_argument("--sf-threads", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--install-deps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calibration-path", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.install_deps:
        installed = install_model_deps(args.model)
        print(f"[phase1_gauntlet] installed deps for {args.model}: {installed}", file=sys.stderr, flush=True)

    sf_path = args.stockfish or ensure_stockfish19()
    device = args.device or default_device()
    hw = gpu_info()
    print(
        f"[phase1_gauntlet] hardware={json.dumps(hw)} device={device} stockfish={sf_path}",
        file=sys.stderr,
        flush=True,
    )

    all_rungs, all_tcs, nodes_per_move = load_gauntlet_config(args.config)
    if args.rungs:
        wanted_rungs = {r.strip() for r in args.rungs.split(",") if r.strip()}
        rungs = tuple(r for r in all_rungs if r.name in wanted_rungs)
    else:
        rungs = all_rungs

    if args.time_controls:
        wanted_tcs = {t.strip() for t in args.time_controls.split(",") if t.strip()}
        tcs = tuple(t for t in all_tcs if t.name in wanted_tcs)
    else:
        tcs = all_tcs

    if not rungs or not tcs:
        raise ValueError("gauntlet selection produced empty rungs or time_controls")

    hf_token = read_hf_token()
    adapter_kwargs: dict[str, Any] = {}
    if args.model.startswith(("allie_", "maia3_", "temporal_", "otter")) and hf_token is not None:
        adapter_kwargs["token"] = hf_token
    if args.model.startswith("maia3_") and args.calibration_path is not None:
        adapter_kwargs["calibration_path"] = args.calibration_path
    if args.model == "matilda":
        adapter_kwargs["engine_cmd"] = str(sf_path)

    reset_peak_vram()
    adapter = load_adapter(args.model, device=device, **adapter_kwargs)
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
                    resign_threshold=args.resign_threshold,
                    sample_moves=args.sample_moves,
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
                    f"[phase1_gauntlet] finished tc={tc.name} games={len(tc_games)} "
                    f"score={per_tc_summary[tc.name]['total_score']:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()

    elapsed_s = time.perf_counter() - t0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = args.output_dir / f"{args.model}_gauntlet.pgn"
    pgn_path.write_text("\n\n".join(pgn_chunks) + ("\n" if pgn_chunks else ""), encoding="utf-8")

    all_rated = [g for g in all_games if g.rung_elo is not None]
    overall_elo = estimate_elo(all_rated, seed=args.seed).to_dict() if all_rated else None
    summary = {
        "model": args.model,
        "adapter_name": adapter.name,
        "model_elo": args.model_elo,
        "nodes_per_move": nodes_per_move,
        "n_games": len(all_games),
        "elapsed_s": round(elapsed_s, 3),
        "peak_vram_mb": peak_vram_mb(),
        "gpu": hw,
        "pgn_path": str(pgn_path),
        "overall_rated_elo_estimate": overall_elo,
        "by_time_control": per_tc_summary,
    }
    summary_path = args.output_dir / f"{args.model}_gauntlet_summary.json"
    text = json.dumps(summary, indent=2, sort_keys=True)
    summary_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
