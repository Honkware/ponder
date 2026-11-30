from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ponder.data.bot_filter import LichessBotFilter
from ponder.data.ingest import (
    DEFAULT_CONFIG_PATH,
    extract_balanced_positions,
    load_eval_config,
    scan_pgn_games,
)
from ponder.schema import CUTOFF_MONTH, GameRecord, write_positions_parquet

LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build strictly pre-cutoff Phase 3 System-1 training corpus.")
    p.add_argument("--months", default="2026-06,2026-07,2026-08")
    p.add_argument("--output", type=Path, default=Path("data/phase3_ablation_corpus.parquet"))
    p.add_argument("--manifest", type=Path, default=Path("data/phase3_ablation_corpus.manifest.json"))
    p.add_argument("--bot-cache", type=Path, default=Path("data/bot_cache.json"))
    p.add_argument("--max-scanned-per-month", type=int, default=800000)
    p.add_argument("--per-stratum-limit", type=int, default=3500)
    p.add_argument("--per-speed-target", type=int, default=65000)
    p.add_argument("--elite-target", type=int, default=20000)
    p.add_argument("--resign-target", type=int, default=15000)
    p.add_argument("--skip-api-bot-lookup", action="store_true", help="Drop cached BOT/TOS accounts without new HTTP lookups")
    p.add_argument("--seed", type=int, default=303)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    months = [m.strip() for m in args.months.split(",") if m.strip()]
    for m in months:
        if m > CUTOFF_MONTH:
            raise ValueError(f"Phase 3 training month {m!r} exceeds cutoff {CUTOFF_MONTH!r}")

    cfg = load_eval_config(DEFAULT_CONFIG_PATH)
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("strata", {})
    cfg["strata"]["positions_per_speed_target"] = args.per_speed_target
    cfg["strata"]["verified_elite_2600_plus_target"] = args.elite_target
    cfg["strata"]["resign_terminal_target"] = args.resign_target

    all_games: list[GameRecord] = []
    for idx, month in enumerate(months):
        url = LICHESS_URL.format(month=month)
        print(f"[build_phase3] scanning pre-cutoff {month} (max_scanned={args.max_scanned_per_month})...", flush=True)
        games = scan_pgn_games(
            url,
            month=month,
            min_plies=16,
            per_stratum_limit=args.per_stratum_limit,
            max_scanned_games=args.max_scanned_per_month,
            seed=args.seed + idx,
            cutoff=None,
        )
        print(f"[build_phase3] {month}: kept {len(games)} games", flush=True)
        all_games.extend(games)

    bf = LichessBotFilter(cache_path=args.bot_cache, min_interval_s=3.0)
    if args.skip_api_bot_lookup:
        flagged = {k for k, v in bf._cache.items() if v.flagged}
        verified_games = [
            g for g in all_games
            if g.white.strip().lower() not in flagged and g.black.strip().lower() not in flagged
        ]
        bf_stats = {
            "mode": "cached_only",
            "cached_flagged_accounts": len(flagged),
            "games_in": len(all_games),
            "games_dropped_cached_bot": len(all_games) - len(verified_games),
            "games_kept": len(verified_games),
        }
    else:
        verified_games, bf_stats = bf.filter_games(all_games, min_elo=2400)
    print(f"[build_phase3] bot filter: {json.dumps(bf_stats)}", flush=True)

    positions = extract_balanced_positions(verified_games, cfg, seed=args.seed)
    write_positions_parquet(positions, args.output, cutoff=None)

    by_speed: dict[str, int] = defaultdict(int)
    n_resign = 0
    n_gt7 = 0
    n_elite = 0
    for p in positions:
        by_speed[p.speed] += 1
        if p.target_resign:
            n_resign += 1
        if p.think_band == "gt_7s":
            n_gt7 += 1
        if p.self_elo >= 2600:
            n_elite += 1

    manifest: dict[str, Any] = {
        "months": months,
        "cutoff_guard": f"<= {CUTOFF_MONTH}",
        "bot_filter": bf_stats,
        "n_positions": len(positions),
        "n_resign": n_resign,
        "n_gt_7s": n_gt7,
        "n_elite_2600_plus": n_elite,
        "by_speed": dict(sorted(by_speed.items())),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[build_phase3] wrote {len(positions)} positions -> {args.output}", flush=True)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
