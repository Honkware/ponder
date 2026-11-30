from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pyarrow.parquet as pq

from ponder.models.coaching import (
    analyze_horizon_trap,
    build_player_coaching_profile,
)
from ponder.models.sys2.features import HORIZONS, MultiHorizonStockfish
from ponder.models.sys2.style import (
    PlayerStyleEncoder,
    aggregate_player_style_stats,
    evaluate_elo_leakage_r2,
    extract_move_style_stats,
    fit_elo_disentangled_projection,
)
from ponder.schema import EvalPosition, read_positions_parquet
from scripts.analyze_phase1 import load_predictions_parquet


def _row_to_eval_pos(row: dict[str, Any]) -> EvalPosition:
    return EvalPosition(
        game_id=str(row["game_id"]),
        month=str(row["month"]),
        ply=int(row["ply"]),
        fen=str(row["fen"]),
        moves_prefix=tuple(row["moves_prefix"] or ()),
        clocks_prefix=tuple(float(x) for x in (row["clocks_prefix"] or ())),
        think_prefix=tuple(float(x) for x in (row["think_prefix"] or ())),
        target_move=str(row["target_move"]),
        target_think_s=None if row["target_think_s"] is None else float(row["target_think_s"]),
        target_resign=bool(row["target_resign"]),
        mover_outcome=int(row["mover_outcome"]),
        self_elo=int(row["self_elo"]),
        opp_elo=int(row["opp_elo"]),
        tc_base=int(row["tc_base"]),
        tc_inc=int(row["tc_inc"]),
        self_clock_before=None if row["self_clock_before"] is None else float(row["self_clock_before"]),
        opp_clock_before=None if row["opp_clock_before"] is None else float(row["opp_clock_before"]),
        speed=str(row["speed"]),
        clock_band=None if row["clock_band"] is None else str(row["clock_band"]),
        think_band=None if row["think_band"] is None else str(row["think_band"]),
        under_30s=None if row["under_30s"] is None else bool(row["under_30s"]),
        phase=str(row["phase"]),
        venue=str(row.get("venue", "lichess")),
    )


def run_style_benchmark(style_parquet: Path, out_encoder_json: Path) -> dict[str, Any]:
    rows = pq.read_table(style_parquet).to_pylist()
    hist_by_p: dict[str, list[np.ndarray]] = defaultdict(list)
    eval_by_p: dict[str, list[np.ndarray]] = defaultdict(list)
    elo_by_p: dict[str, list[int]] = defaultdict(list)

    for r in rows:
        pos = _row_to_eval_pos(r)
        pid = str(r["player_id"])
        vec = extract_move_style_stats(pos)
        elo_by_p[pid].append(pos.self_elo)
        if r["split"] == "history":
            hist_by_p[pid].append(vec)
        else:
            eval_by_p[pid].append(vec)

    players = sorted(p for p in hist_by_p if len(hist_by_p[p]) >= 25 and len(eval_by_p[p]) >= 15)
    raw_hist = []
    raw_eval = []
    confs_hist = []
    confs_eval = []
    elos = []
    for p in players:
        mh, ch = aggregate_player_style_stats(hist_by_p[p])
        me, ce = aggregate_player_style_stats(eval_by_p[p])
        raw_hist.append(mh)
        raw_eval.append(me)
        confs_hist.append(ch)
        confs_eval.append(ce)
        elos.append(float(np.mean(elo_by_p[p])))

    X_hist = np.stack(raw_hist, axis=0)
    X_eval = np.stack(raw_eval, axis=0)
    elos_arr = np.asarray(elos, dtype=np.float64)

    # Fit nullspace Elo-disentangled projection on first half of players, evaluate on held-out second half.
    n_fit = len(players) // 2
    encoder = fit_elo_disentangled_projection(X_hist[:n_fit], elos_arr[:n_fit])
    out_encoder_json.parent.mkdir(parents=True, exist_ok=True)
    encoder.save(out_encoder_json)

    Z_hist_val = np.stack(
        [encoder.encode(X_hist[i], confs_hist[i]) for i in range(n_fit, len(players))],
        axis=0,
    )
    Z_eval_val = np.stack(
        [encoder.encode(X_eval[i], confs_eval[i]) for i in range(n_fit, len(players))],
        axis=0,
    )
    elos_val = elos_arr[n_fit:]

    raw_r2 = evaluate_elo_leakage_r2(X_hist[n_fit:], elos_val, seed=42)
    style_r2 = evaluate_elo_leakage_r2(Z_hist_val, elos_val, seed=42)

    # Within-player stability: cosine similarity of player's games 1-2 vs game 3+ vs same-Elo other players.
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        return 0.0 if (na < 1e-9 or nb < 1e-9) else float(np.dot(a, b) / (na * nb))

    self_sims = [_cos(Z_hist_val[i], Z_eval_val[i]) for i in range(len(Z_hist_val))]
    other_sims = []
    top1_reid = 0
    top5_reid = 0
    for i in range(len(Z_hist_val)):
        sims = [_cos(Z_hist_val[i], Z_eval_val[j]) for j in range(len(Z_eval_val))]
        rank = 1 + sum(1 for j, s in enumerate(sims) if j != i and s >= sims[i])
        if rank == 1:
            top1_reid += 1
        if rank <= 5:
            top5_reid += 1
        for j, s in enumerate(sims):
            if j != i and abs(elos_val[i] - elos_val[j]) <= 200.0:
                other_sims.append(s)

    n_val = len(Z_hist_val)
    return {
        "n_players_total": len(players),
        "n_players_fit": n_fit,
        "n_players_heldout": n_val,
        "mean_history_moves": round(float(np.mean([len(hist_by_p[p]) for p in players])), 1),
        "mean_eval_moves": round(float(np.mean([len(eval_by_p[p]) for p in players])), 1),
        "raw_24d_elo_r2": round(float(raw_r2), 4),
        "disentangled_32d_elo_r2": round(float(style_r2), 4),
        "gate2_elo_leakage_pass": bool(style_r2 < 0.15),
        "within_player_cosine": round(float(np.mean(self_sims)), 4),
        "same_elo_other_player_cosine": round(float(np.mean(other_sims)), 4) if other_sims else 0.0,
        "player_reid_top1": round(top1_reid / max(1, n_val), 4),
        "player_reid_top5": round(top5_reid / max(1, n_val), 4),
        "random_baseline_top1": round(1.0 / max(1, n_val), 4),
    }


def run_coaching_showcase(
    eval_parquet: Path,
    preds_parquet: Path,
    sf_path: Path,
    style_parquet: Path,
    encoder_path: Path,
) -> dict[str, Any]:
    from ponder.eval.forensics import StockfishEvaluator
    from ponder.models.coaching import eval_fn_from_uci

    positions = [p for p in read_positions_parquet(eval_parquet) if not p.target_resign and p.think_band == "gt_7s"][:12]
    traps: list[dict[str, Any]] = []
    with StockfishEvaluator(sf_path, threads=1, hash_mb=32) as sf:
        eval_fn = eval_fn_from_uci(sf)
        for pos in positions:
            tb = analyze_horizon_trap(
                pos,
                pos.target_move,
                eval_fn,
                horizons=(1, 2, 3, 4, 6),
            )
            traps.append(
                {
                    "game_id": pos.game_id,
                    "ply": pos.ply,
                    "self_elo": pos.self_elo,
                    "speed": pos.speed,
                    "breakdown": tb.to_dict(),
                }
            )

    rows = pq.read_table(style_parquet).to_pylist()
    first_pid = str(rows[0]["player_id"])
    p_positions = [_row_to_eval_pos(r) for r in rows if str(r["player_id"]) == first_pid and r["split"] == "history"]
    encoder = PlayerStyleEncoder.load(encoder_path)
    profile = build_player_coaching_profile(first_pid, p_positions, style_encoder=encoder)
    return {
        "n_gt7s_traps_analyzed": len(traps),
        "trap_category_counts": {
            cat: sum(1 for t in traps if t["breakdown"]["category"] == cat)
            for cat in sorted({t["breakdown"]["category"] for t in traps})
        },
        "sample_traps": traps[:4],
        "sample_player_profile": profile.to_dict(),
    }


def main() -> int:
    out_dir = Path("results/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_path = out_dir / "style_encoder_nullspace.json"
    style_res = run_style_benchmark(Path("data/phase2_style_eval.parquet"), enc_path)
    print("=== POST-CUTOFF 2-GAME STYLE BENCHMARK ===", flush=True)
    print(json.dumps(style_res, indent=2, sort_keys=True), flush=True)

    sf_path = Path.home() / ".cache/ponder/stockfish19/stockfish"
    coaching_res = run_coaching_showcase(
        Path("data/phase1_cal_4k.parquet"),
        Path("results/phase1/preds_temporal_23m.parquet"),
        sf_path,
        Path("data/phase2_style_eval.parquet"),
        enc_path,
    )
    print("=== COACHING API V1 SHOWCASE ===", flush=True)
    print(json.dumps(coaching_res["trap_category_counts"], indent=2), flush=True)

    (out_dir / "style_and_coaching_eval.json").write_text(
        json.dumps({"style": style_res, "coaching": coaching_res}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
