from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ponder.data.bot_filter import LichessBotFilter
from ponder.data.ingest import (
    DEFAULT_CONFIG_PATH,
    extract_balanced_positions,
    load_eval_config,
    scan_pgn_games,
)
from ponder.schema import (
    CUTOFF_MONTH,
    EvalPosition,
    GameRecord,
    write_positions_parquet,
)

LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def _assert_pre_cutoff(month: str, cutoff: str) -> None:
    if month > cutoff:
        raise ValueError(
            f"Phase 2 training month {month!r} exceeds cutoff {cutoff!r}; "
            "must stay strictly <= cutoff to avoid leaking into Phase 1 eval."
        )


def build_train_dataset(
    *,
    months: list[str],
    output: Path,
    manifest_path: Path,
    bot_cache: Path,
    max_scanned_per_month: int,
    per_stratum_limit: int,
    per_speed_target: int,
    elite_target: int,
    seed: int,
) -> None:
    cfg = load_eval_config(DEFAULT_CONFIG_PATH)
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("strata", {})
    cfg["strata"]["positions_per_speed_target"] = per_speed_target
    cfg["strata"]["verified_elite_2600_plus_target"] = elite_target
    cfg["strata"]["resign_terminal_target"] = 0

    all_games: list[GameRecord] = []
    for idx, month in enumerate(months):
        _assert_pre_cutoff(month, CUTOFF_MONTH)
        url = LICHESS_URL.format(month=month)
        print(
            f"[build_phase2] scanning pre-cutoff {month} (max_scanned={max_scanned_per_month})...",
            flush=True,
        )
        games = scan_pgn_games(
            url,
            month=month,
            min_plies=16,
            per_stratum_limit=per_stratum_limit,
            max_scanned_games=max_scanned_per_month,
            seed=seed + idx,
            cutoff=None,
        )
        print(f"[build_phase2] {month}: kept {len(games)} games", flush=True)
        all_games.extend(games)

    bf = LichessBotFilter(cache_path=bot_cache, min_interval_s=3.0)
    verified_games, bf_stats = bf.filter_games(all_games, min_elo=2400)
    print(f"[build_phase2] bot filter: {json.dumps(bf_stats)}", flush=True)

    positions = extract_balanced_positions(verified_games, cfg, seed=seed)
    # Keep only non-terminal move positions for System-2 reranker training.
    move_positions = [p for p in positions if not p.target_resign and p.target_move]
    write_positions_parquet(move_positions, output, cutoff=None)

    by_speed: dict[str, int] = defaultdict(int)
    by_think: dict[str, int] = defaultdict(int)
    by_clock: dict[str, int] = defaultdict(int)
    n_elite = 0
    for p in move_positions:
        by_speed[p.speed] += 1
        by_think[p.think_band or "unknown"] += 1
        by_clock[p.clock_band or "unknown"] += 1
        if p.self_elo >= 2600:
            n_elite += 1

    manifest: dict[str, Any] = {
        "months": months,
        "cutoff_guard": f"<= {CUTOFF_MONTH}",
        "n_games_scanned": len(all_games),
        "n_games_verified": len(verified_games),
        "bot_filter": bf_stats,
        "n_positions": len(move_positions),
        "n_elite_2600_plus": n_elite,
        "by_speed": dict(sorted(by_speed.items())),
        "by_think_band": dict(sorted(by_think.items())),
        "by_clock_band": dict(sorted(by_clock.items())),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[build_phase2] wrote {len(move_positions)} positions -> {output}", flush=True)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


def build_style_eval_dataset(
    *,
    month: str,
    output: Path,
    bot_cache: Path,
    max_scanned: int,
    target_players: int,
    min_games_per_player: int,
    seed: int,
) -> None:
    if month <= CUTOFF_MONTH:
        raise ValueError(f"style eval month {month!r} must be strictly > {CUTOFF_MONTH}")
    url = LICHESS_URL.format(month=month)
    print(f"[build_phase2_style] scanning {month} (max_scanned={max_scanned})...", flush=True)
    games = scan_pgn_games(
        url,
        month=month,
        min_plies=24,
        per_stratum_limit=5000,
        max_scanned_games=max_scanned,
        seed=seed,
        cutoff=CUTOFF_MONTH,
    )
    bf = LichessBotFilter(cache_path=bot_cache, min_interval_s=3.0)
    verified, bf_stats = bf.filter_games(games, min_elo=2400)
    print(f"[build_phase2_style] verified {len(verified)} games, bot_filter={bf_stats}", flush=True)

    by_player: dict[str, list[tuple[GameRecord, str]]] = defaultdict(list)
    for g in verified:
        if g.white and g.white != "?":
            by_player[g.white].append((g, "white"))
        if g.black and g.black != "?":
            by_player[g.black].append((g, "black"))

    eligible = [
        (player, glist)
        for player, glist in by_player.items()
        if len(glist) >= min_games_per_player
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    selected = eligible[:target_players]
    print(
        f"[build_phase2_style] found {len(eligible)} players with >= {min_games_per_player} games; keeping {len(selected)}",
        flush=True,
    )

    import chess
    from ponder.schema import clock_bucket, compute_think_times, game_phase, outcome_for_mover, speed_bucket, think_bucket

    rows: list[dict[str, Any]] = []
    for player, glist in selected:
        glist_sorted = sorted(glist, key=lambda x: x[0].game_id)
        for g_idx, (g, color) in enumerate(glist_sorted[:4]):
            split = "history" if g_idx < 2 else "eval"
            board = chess.Board()
            clocks = g.clocks_after
            thinks = compute_think_times(clocks, g.tc_base, g.tc_inc) if clocks else ()
            want_white = color == "white"
            spd = speed_bucket(g.tc_base, g.tc_inc)
            for ply, uci in enumerate(g.moves):
                is_white_turn = ply % 2 == 0
                if is_white_turn == want_white and ply >= 8:
                    self_elo = g.white_elo if want_white else g.black_elo
                    opp_elo = g.black_elo if want_white else g.white_elo
                    self_clk = clocks[ply - 2] if (ply >= 2 and ply - 2 < len(clocks)) else float(g.tc_base)
                    opp_clk = clocks[ply - 1] if (ply >= 1 and ply - 1 < len(clocks)) else float(g.tc_base)
                    think_s = thinks[ply] if ply < len(thinks) else None
                    rows.append(
                        {
                            "player_id": player,
                            "split": split,
                            "game_index": g_idx,
                            "game_id": g.game_id,
                            "month": g.month,
                            "ply": ply,
                            "fen": board.fen(),
                            "moves_prefix": list(g.moves[:ply]),
                            "clocks_prefix": list(clocks[:ply]) if clocks else [],
                            "think_prefix": list(thinks[:ply]) if thinks else [],
                            "target_move": uci,
                            "target_think_s": think_s,
                            "target_resign": False,
                            "mover_outcome": outcome_for_mover(g.result, is_white_turn),
                            "self_elo": self_elo,
                            "opp_elo": opp_elo,
                            "tc_base": g.tc_base,
                            "tc_inc": g.tc_inc,
                            "speed": spd,
                            "phase": game_phase(board, ply),
                            "self_clock_before": self_clk,
                            "opp_clock_before": opp_clk,
                            "clock_band": clock_bucket(self_clk, g.tc_base),
                            "think_band": None if think_s is None else think_bucket(think_s),
                            "under_30s": self_clk < 30.0,
                            "venue": g.venue,
                        }
                    )
                board.push_uci(uci)

    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, output)
    n_hist = sum(1 for r in rows if r["split"] == "history")
    n_eval = sum(1 for r in rows if r["split"] == "eval")
    print(
        f"[build_phase2_style] wrote {len(rows)} player moves ({n_hist} history, {n_eval} eval) "
        f"across {len(selected)} players -> {output}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build strictly pre-cutoff Phase 2 training set and post-cutoff player style eval set.")
    p.add_argument("--mode", choices=("train", "style_eval", "both"), default="both")
    p.add_argument("--train-months", default="2026-07,2026-08")
    p.add_argument("--train-out", type=Path, default=Path("data/phase2_train_raw.parquet"))
    p.add_argument("--train-manifest", type=Path, default=Path("data/phase2_train_raw.manifest.json"))
    p.add_argument("--style-month", default="2026-09")
    p.add_argument("--style-out", type=Path, default=Path("data/phase2_style_eval.parquet"))
    p.add_argument("--bot-cache", type=Path, default=Path("data/bot_cache.json"))
    p.add_argument("--max-scanned-per-month", type=int, default=600000)
    p.add_argument("--per-stratum-limit", type=int, default=2000)
    p.add_argument("--per-speed-target", type=int, default=20000)
    p.add_argument("--elite-target", type=int, default=12000)
    p.add_argument("--style-players", type=int, default=180)
    p.add_argument("--seed", type=int, default=101)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode in ("train", "both"):
        months = [m.strip() for m in args.train_months.split(",") if m.strip()]
        build_train_dataset(
            months=months,
            output=args.train_out,
            manifest_path=args.train_manifest,
            bot_cache=args.bot_cache,
            max_scanned_per_month=args.max_scanned_per_month,
            per_stratum_limit=args.per_stratum_limit,
            per_speed_target=args.per_speed_target,
            elite_target=args.elite_target,
            seed=args.seed,
        )
    if args.mode in ("style_eval", "both"):
        build_style_eval_dataset(
            month=args.style_month,
            output=args.style_out,
            bot_cache=args.bot_cache,
            max_scanned=400000,
            target_players=args.style_players,
            min_games_per_player=3,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
