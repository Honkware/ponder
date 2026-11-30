from __future__ import annotations

import argparse
import json
from pathlib import Path

from ponder.data.bot_filter import LichessBotFilter
from ponder.data.ingest import (
    DEFAULT_CONFIG_PATH,
    build_manifest,
    extract_balanced_positions,
    load_eval_config,
    scan_pgn_games,
)
from ponder.schema import CUTOFF_MONTH, GameRecord, check_month, write_positions_parquet


LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build balanced post-cutoff Phase 1 eval Parquet across months.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--output", type=Path, default=Path("data/phase1_eval.parquet"))
    p.add_argument("--manifest", type=Path, default=Path("data/phase1_eval.manifest.json"))
    p.add_argument("--bot-cache", type=Path, default=Path("data/bot_cache.json"))
    p.add_argument("--max-scanned-per-month", type=int, default=400000)
    p.add_argument("--per-stratum-limit", type=int, default=800)
    p.add_argument("--per-speed-target", type=int, default=8000)
    p.add_argument("--elite-target", type=int, default=4000)
    p.add_argument("--resign-target", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_eval_config(args.config)
    cutoff = cfg.get("cutoff_month", CUTOFF_MONTH)
    months = list(cfg.get("eval_months", ["2026-09", "2026-10"]))
    min_game_plies = int(cfg.get("min_game_plies", 16))
    bot_verify_min_elo = int(cfg.get("bot_verify_min_elo", 2400))

    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("strata", {})
    cfg["strata"]["positions_per_speed_target"] = args.per_speed_target
    cfg["strata"]["verified_elite_2600_plus_target"] = args.elite_target
    cfg["strata"]["resign_terminal_target"] = args.resign_target

    all_games: list[GameRecord] = []
    for i, month in enumerate(months):
        check_month(month, cutoff)
        url = LICHESS_URL.format(month=month)
        print(f"[build_phase1] scanning {month} (max_scanned={args.max_scanned_per_month})...", flush=True)
        month_games = scan_pgn_games(
            url,
            month=month,
            min_plies=min_game_plies,
            per_stratum_limit=args.per_stratum_limit,
            max_scanned_games=args.max_scanned_per_month,
            seed=args.seed + i,
            cutoff=cutoff,
        )
        print(f"[build_phase1] {month}: kept {len(month_games)} games from scanner", flush=True)
        all_games.extend(month_games)

    bf = LichessBotFilter(cache_path=args.bot_cache)
    verified_games, bf_stats = bf.filter_games(all_games, min_elo=bot_verify_min_elo)
    print(f"[build_phase1] bot filter: {json.dumps(bf_stats)}", flush=True)

    positions = extract_balanced_positions(verified_games, cfg, seed=args.seed)
    write_positions_parquet(positions, args.output, cutoff=cutoff)

    manifest = build_manifest(
        positions,
        config=cfg,
        month=",".join(months),
        seed=args.seed,
        games_scanned=len(all_games),
        games_verified=len(verified_games),
        bot_filter_stats=bf_stats,
        output_parquet=args.output,
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[build_phase1] wrote {len(positions)} positions -> {args.output}", flush=True)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
