from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from typing import Iterable, Sequence

import chess

from ponder.data.bot_filter import LichessBotFilter
from ponder.schema import (
    CUTOFF_MONTH,
    EvalPosition,
    GameRecord,
    check_month,
    extract_position,
    outcome_for_mover,
    speed_bucket,
    write_games_jsonl_gz,
    write_positions_parquet,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "phase1_eval.json"


def load_eval_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_ponder_scan_binary(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("PONDER_SCAN_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / "ponder-scan")
    candidates.append(repo_root / "target" / "debug" / "ponder-scan")
    which_bin = shutil.which("ponder-scan")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "ponder-scan binary not found; build it with `cargo build --release -p ponder-scan`"
    )


def elo_bin_label(elo: int, edges: Sequence[int]) -> str:
    if not edges:
        return "all"
    if elo < edges[0]:
        return f"lt_{edges[0]}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= elo < hi:
            return f"{lo}_{hi}"
    return f"{edges[-1]}_plus"


def _det_rank(seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()


def _det_int(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _waterfill_select[T](
    groups: dict[str, list[tuple[bytes, T]]],
    target: int,
) -> list[T]:
    if target <= 0 or not groups:
        return []
    ordered_keys = sorted(groups)
    sorted_groups = {
        k: [item for _, item in sorted(groups[k], key=lambda pair: pair[0])]
        for k in ordered_keys
        if groups[k]
    }
    if not sorted_groups:
        return []

    total_available = sum(len(v) for v in sorted_groups.values())
    if total_available <= target:
        out: list[T] = []
        for k in sorted(sorted_groups):
            out.extend(sorted_groups[k])
        return out

    alloc: dict[str, int] = {k: 0 for k in sorted_groups}
    remaining = target
    active = sorted(sorted_groups)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: list[str] = []
        for k in active:
            if remaining == 0:
                break
            cap = len(sorted_groups[k]) - alloc[k]
            take = min(cap, share, remaining)
            alloc[k] += take
            remaining -= take
            if alloc[k] < len(sorted_groups[k]):
                next_active.append(k)
        active = next_active

    out = []
    for k in sorted(sorted_groups):
        out.extend(sorted_groups[k][: alloc[k]])
    return out


def is_resignation_terminal(game: GameRecord) -> tuple[bool, chess.Board | None]:
    if game.termination != "normal" or game.result not in ("1-0", "0-1"):
        return False, None
    board = chess.Board()
    for mv in game.moves:
        board.push_uci(mv)
    if board.is_game_over(claim_draw=False):
        return False, None
    white_to_move = board.turn == chess.WHITE
    if outcome_for_mover(game.result, white_to_move) != -1:
        return False, None
    return True, board


def scan_pgn_games(
    source: str | Path,
    *,
    month: str,
    min_plies: int = 16,
    per_stratum_limit: int | None = None,
    max_games: int | None = None,
    max_scanned_games: int | None = None,
    seed: int = 42,
    scanner_bin: str | Path | None = None,
    cutoff: str | None = CUTOFF_MONTH,
) -> list[GameRecord]:
    check_month(month, cutoff)
    binary = find_ponder_scan_binary(scanner_bin)

    src_str = str(source)
    is_url = src_str.startswith("http://") or src_str.startswith("https://")
    is_zst = src_str.endswith(".zst")

    scan_cmd = [
        str(binary),
        "--month",
        month,
        "--min-plies",
        str(min_plies),
        "--seed",
        str(seed),
    ]
    if per_stratum_limit is not None:
        scan_cmd.extend(["--per-stratum-limit", str(per_stratum_limit)])
    if max_games is not None:
        scan_cmd.extend(["--max-games", str(max_games)])
    if max_scanned_games is not None:
        scan_cmd.extend(["--max-scanned-games", str(max_scanned_games)])

    early_stop = max_games is not None or max_scanned_games is not None
    upstream: list[subprocess.Popen] = []
    try:
        if is_url:
            curl_proc = subprocess.Popen(
                ["curl", "-fsSL", src_str],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            upstream.append(curl_proc)
            assert curl_proc.stdout is not None
            if is_zst:
                zstd_proc = subprocess.Popen(
                    ["zstd", "-dc"],
                    stdin=curl_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                curl_proc.stdout.close()
                upstream.append(zstd_proc)
                scanner_stdin = zstd_proc.stdout
            else:
                scanner_stdin = curl_proc.stdout
            scan_proc = subprocess.Popen(
                scan_cmd,
                stdin=scanner_stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if scanner_stdin is not None:
                scanner_stdin.close()
        elif is_zst:
            zstd_proc = subprocess.Popen(
                ["zstd", "-dc", src_str],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            upstream.append(zstd_proc)
            assert zstd_proc.stdout is not None
            scan_proc = subprocess.Popen(
                scan_cmd,
                stdin=zstd_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            zstd_proc.stdout.close()
        else:
            scan_cmd.append(src_str)
            scan_proc = subprocess.Popen(
                scan_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        assert scan_proc.stdout is not None
        games: list[GameRecord] = []
        for raw_line in scan_proc.stdout:
            line = raw_line.decode("utf-8").strip()
            if line:
                games.append(GameRecord.from_dict(json.loads(line)))
        scan_proc.stdout.close()

        scan_stderr = scan_proc.stderr.read().decode("utf-8", errors="replace") if scan_proc.stderr else ""
        scan_rc = scan_proc.wait()

        if scan_rc != 0:
            for proc in upstream:
                proc.terminate()
                proc.wait()
            raise RuntimeError(f"ponder-scan failed (exit {scan_rc}): {scan_stderr.strip()}")

        # If max_games or max_scanned_games stopped ponder-scan early, terminate upstream cleanly.
        for proc in upstream:
            if early_stop and proc.poll() is None:
                proc.terminate()
            rc = proc.wait()
            if not early_stop and rc != 0:
                err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"upstream pipeline process failed (exit {rc}): {err_txt.strip()}")

        return games
    finally:
        for proc in upstream:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def _extract_move_worker(item: tuple[GameRecord, int]) -> EvalPosition:
    game, ply = item
    return extract_position(game, ply=ply, terminal_resign=False)


def _extract_resign_worker(game: GameRecord) -> tuple[str, bytes, EvalPosition] | None:
    is_resign, board = is_resignation_terminal(game)
    if not is_resign or board is None:
        return None
    pos = extract_position(game, ply=len(game.moves), terminal_resign=True)
    return speed_bucket(game.tc_base, game.tc_inc), b"", pos


def _maybe_resignation_candidate(game: GameRecord) -> bool:
    if game.termination != "normal" or game.result not in ("1-0", "0-1"):
        return False
    return outcome_for_mover(game.result, len(game.moves) % 2 == 0) == -1


def extract_balanced_positions(
    games: Iterable[GameRecord],
    config: dict,
    *,
    seed: int = 42,
    workers: int | None = None,
) -> list[EvalPosition]:
    from concurrent.futures import ProcessPoolExecutor

    min_ply = int(config.get("min_ply_move_eval", 8))
    min_game_plies = int(config.get("min_game_plies", 16))
    strata = config.get("strata", {})
    elo_edges = [int(e) for e in strata.get("elo_edges", [600, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 3200])]
    per_speed_target = int(strata.get("positions_per_speed_target", 40000))
    elite_target = int(strata.get("verified_elite_2600_plus_target", 20000))
    resign_target = int(strata.get("resign_terminal_target", 10000))

    regular_by_speed: dict[str, dict[str, list[tuple[bytes, tuple[GameRecord, int]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    elite_by_speed: dict[str, list[tuple[bytes, tuple[GameRecord, int]]]] = defaultdict(list)
    resign_candidates_by_speed: dict[str, list[tuple[bytes, GameRecord]]] = defaultdict(list)

    for game in games:
        n_moves = len(game.moves)
        if n_moves < min_game_plies or n_moves <= min_ply:
            continue

        rng = random.Random(_det_int(seed, f"{game.game_id}:ply"))
        chosen_ply = rng.randrange(min_ply, n_moves)
        self_elo = game.white_elo if chosen_ply % 2 == 0 else game.black_elo
        spd = speed_bucket(game.tc_base, game.tc_inc)

        rank = _det_rank(seed, f"{game.game_id}:move")
        if self_elo >= 2600:
            elite_by_speed[spd].append((rank, (game, chosen_ply)))
        else:
            e_bin = elo_bin_label(self_elo, elo_edges)
            regular_by_speed[spd][e_bin].append((rank, (game, chosen_ply)))

        if _maybe_resignation_candidate(game):
            resign_rank = _det_rank(seed, f"{game.game_id}:resign")
            resign_candidates_by_speed[spd].append((resign_rank, game))

    selected_moves: list[tuple[GameRecord, int]] = []
    for spd in sorted(regular_by_speed):
        selected_moves.extend(_waterfill_select(regular_by_speed[spd], per_speed_target))
    selected_moves.extend(_waterfill_select(elite_by_speed, elite_target))

    # Oversample resignation candidates 2x before checkmate filtering so waterfill matches quota.
    resign_pool = _waterfill_select(resign_candidates_by_speed, resign_target * 2)

    n_workers = workers if workers is not None else min(os.cpu_count() or 1, 8)
    use_pool = n_workers > 1 and (len(selected_moves) + len(resign_pool)) >= 500

    selected: list[EvalPosition] = []
    resign_verified_by_speed: dict[str, list[tuple[bytes, EvalPosition]]] = defaultdict(list)

    if use_pool:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            selected.extend(pool.map(_extract_move_worker, selected_moves, chunksize=128))
            for game, res in zip(
                resign_pool,
                pool.map(_extract_resign_worker, resign_pool, chunksize=128),
                strict=True,
            ):
                if res is not None:
                    spd, _, pos = res
                    resign_verified_by_speed[spd].append((_det_rank(seed, f"{game.game_id}:resign"), pos))
    else:
        for game, chosen_ply in selected_moves:
            selected.append(extract_position(game, ply=chosen_ply, terminal_resign=False))
        for game in resign_pool:
            is_resign, _ = is_resignation_terminal(game)
            if is_resign:
                pos = extract_position(game, ply=len(game.moves), terminal_resign=True)
                spd = speed_bucket(game.tc_base, game.tc_inc)
                resign_verified_by_speed[spd].append((_det_rank(seed, f"{game.game_id}:resign"), pos))

    selected.extend(_waterfill_select(resign_verified_by_speed, resign_target))
    selected.sort(key=lambda p: (p.month, p.speed, p.target_resign, p.game_id, p.ply))
    return selected


def build_manifest(
    positions: Sequence[EvalPosition],
    *,
    config: dict,
    month: str,
    seed: int,
    games_scanned: int,
    games_verified: int,
    bot_filter_stats: dict[str, int],
    output_parquet: str | Path,
) -> dict:
    elo_edges = [
        int(e)
        for e in config.get("strata", {}).get(
            "elo_edges", [600, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 3200]
        )
    ]

    by_speed: Counter[str] = Counter()
    by_clock_band: Counter[str] = Counter()
    by_think_band: Counter[str] = Counter()
    by_phase: Counter[str] = Counter()
    by_elo_bin: Counter[str] = Counter()
    under_30s_count = 0
    move_eval_count = 0
    resign_count = 0
    elite_2600_count = 0

    for pos in positions:
        by_speed[pos.speed] += 1
        by_phase[pos.phase] += 1
        by_elo_bin[elo_bin_label(pos.self_elo, elo_edges)] += 1
        if pos.clock_band is not None:
            by_clock_band[pos.clock_band] += 1
        if pos.think_band is not None:
            by_think_band[pos.think_band] += 1
        if pos.under_30s:
            under_30s_count += 1
        if pos.target_resign:
            resign_count += 1
        else:
            move_eval_count += 1
        if pos.self_elo >= 2600 and not pos.target_resign:
            elite_2600_count += 1

    return {
        "benchmark_version": config.get("benchmark_version", "phase1-v1"),
        "month": month,
        "cutoff_month": config.get("cutoff_month", CUTOFF_MONTH),
        "seed": seed,
        "output_parquet": str(output_parquet),
        "games_scanned": games_scanned,
        "games_verified": games_verified,
        "bot_filter_stats": bot_filter_stats,
        "total_positions": len(positions),
        "move_eval_positions": move_eval_count,
        "resign_terminal_positions": resign_count,
        "verified_elite_2600_plus_positions": elite_2600_count,
        "under_30s_positions": under_30s_count,
        "counts_by_speed": dict(sorted(by_speed.items())),
        "counts_by_clock_band": dict(sorted(by_clock_band.items())),
        "counts_by_think_band": dict(sorted(by_think_band.items())),
        "counts_by_phase": dict(sorted(by_phase.items())),
        "counts_by_elo_bin": dict(sorted(by_elo_bin.items())),
    }


def run_ingest(
    *,
    source: str | Path,
    month: str,
    output_parquet: str | Path,
    manifest_path: str | Path | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    games_out: str | Path | None = None,
    bot_filter: LichessBotFilter | None = None,
    bot_cache_path: str | Path | None = None,
    per_stratum_limit: int | None = None,
    max_games: int | None = None,
    seed: int = 42,
    scanner_bin: str | Path | None = None,
) -> dict:
    config = load_eval_config(config_path)
    cutoff = config.get("cutoff_month", CUTOFF_MONTH)
    check_month(month, cutoff)

    min_game_plies = int(config.get("min_game_plies", 16))
    bot_verify_min_elo = int(config.get("bot_verify_min_elo", 2400))

    scanned_games = scan_pgn_games(
        source,
        month=month,
        min_plies=min_game_plies,
        per_stratum_limit=per_stratum_limit,
        max_games=max_games,
        seed=seed,
        scanner_bin=scanner_bin,
        cutoff=cutoff,
    )

    bf = bot_filter if bot_filter is not None else LichessBotFilter(cache_path=bot_cache_path)
    verified_games, bf_stats = bf.filter_games(scanned_games, min_elo=bot_verify_min_elo)

    if games_out is not None:
        write_games_jsonl_gz(verified_games, games_out)

    positions = extract_balanced_positions(verified_games, config, seed=seed)
    out_pq = Path(output_parquet)
    write_positions_parquet(positions, out_pq, cutoff=cutoff)

    manifest = build_manifest(
        positions,
        config=config,
        month=month,
        seed=seed,
        games_scanned=len(scanned_games),
        games_verified=len(verified_games),
        bot_filter_stats=bf_stats,
        output_parquet=out_pq,
    )
    m_path = (
        Path(manifest_path)
        if manifest_path is not None
        else out_pq.with_suffix(".manifest.json")
    )
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest Lichess PGNs via ponder-scan into balanced ponder EvalPosition Parquet."
    )
    parser.add_argument("--input", required=True, help="Local .pgn/.pgn.zst path or Lichess URL")
    parser.add_argument("--month", required=True, help="Post-cutoff month in YYYY-MM format")
    parser.add_argument("--output", required=True, help="Output Parquet file path")
    parser.add_argument("--manifest", default=None, help="Output manifest JSON path")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Eval config JSON path")
    parser.add_argument("--games-out", default=None, help="Optional verified GameRecord .jsonl.gz output")
    parser.add_argument("--bot-cache", default=None, help="Persistent JSON cache for Lichess bot filter")
    parser.add_argument("--per-stratum-limit", type=int, default=None, help="Max games per stratum in ponder-scan")
    parser.add_argument("--max-games", type=int, default=None, help="Max total games scanned (for smoke tests)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--scanner-bin", default=None, help="Path to ponder-scan binary")
    args = parser.parse_args(argv)

    manifest = run_ingest(
        source=args.input,
        month=args.month,
        output_parquet=args.output,
        manifest_path=args.manifest,
        config_path=args.config,
        games_out=args.games_out,
        bot_cache_path=args.bot_cache,
        per_stratum_limit=args.per_stratum_limit,
        max_games=args.max_games,
        seed=args.seed,
        scanner_bin=args.scanner_bin,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
