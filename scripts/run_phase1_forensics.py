from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess

from ponder.eval.forensics import (
    MOVE_CLASSES,
    StockfishEvaluator,
    classify_blunder,
    classify_candidates,
    class_l1_error,
    expected_class_distribution,
    expected_cpls_by_class,
    mhpd_error,
    severity_mae,
)
from ponder.eval.metrics import validate_move_probs
from ponder.schema import CUTOFF_MONTH, EvalPosition, Prediction, read_positions_parquet
from scripts.analyze_phase1 import load_predictions_parquet


def _annotate_chunk(
    items: list[tuple[str, int, str, str]],
    sf_path: str,
    nodes: int,
    blunder_reply_nodes: int,
    hash_mb: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with StockfishEvaluator(sf_path, threads=1, hash_mb=hash_mb) as ev:
        for game_id, ply, fen, target_move in items:
            board = chess.Board(fen)
            legal_moves = [mv.uci() for mv in board.legal_moves]
            if not legal_moves:
                continue
            cands = ev.evaluate(board, nodes=nodes, multipv=len(legal_moves))
            if not cands:
                continue
            ann_map = classify_candidates(cands)
            cand_by_uci = {c.move_uci: c for c in cands}

            # Fill any rare legal move omitted by multipv with a 1-ply fallback.
            missing = [u for u in legal_moves if u not in ann_map]
            if missing:
                worst_wdl = min(a.wdl_expected for a in ann_map.values())
                worst_cpl = max(a.cpl for a in ann_map.values())
                best_wdl = max(a.wdl_expected for a in ann_map.values())
                for u in missing:
                    ann_map[u] = type(next(iter(ann_map.values())))(
                        move_uci=u,
                        move_class="blunder" if (best_wdl - worst_wdl) > 0.20 else "mistake",
                        wp_drop=max(0.0, best_wdl - worst_wdl),
                        cpl=worst_cpl,
                        cp_clipped=-1000.0,
                        wdl_expected=worst_wdl,
                    )

            blunder_types: dict[str, str] = {}
            for uci, ann in ann_map.items():
                if ann.move_class != "blunder":
                    continue
                cand = cand_by_uci.get(uci)
                if cand is not None and len(cand.pv) >= 2:
                    reply_uci = cand.pv[1]
                    b_after = board.copy(stack=False)
                    mv = chess.Move.from_uci(uci)
                    b_after.push(mv)
                    reply_mv = chess.Move.from_uci(reply_uci)
                    if reply_mv in b_after.legal_moves:
                        blunder_types[uci] = classify_blunder(
                            board,
                            mv,
                            type(cand)(
                                move_uci=reply_uci,
                                cp=cand.cp,
                                mate=cand.mate,
                                wdl_expected=1.0 - cand.wdl_expected,
                                pv=cand.pv[1:],
                            ),
                        )
                        continue
                b_after = board.copy(stack=False)
                mv = chess.Move.from_uci(uci)
                b_after.push(mv)
                replies = ev.evaluate(b_after, nodes=blunder_reply_nodes, multipv=1)
                if replies:
                    blunder_types[uci] = classify_blunder(board, mv, replies[0])
                else:
                    blunder_types[uci] = "tactical_oversight"

            rows.append(
                {
                    "game_id": game_id,
                    "ply": ply,
                    "target_move": target_move,
                    "classes": {u: ann_map[u].move_class for u in legal_moves},
                    "cpls": {u: round(ann_map[u].cpl, 2) for u in legal_moves},
                    "blunder_types": blunder_types,
                }
            )
    return rows


def annotate_positions(
    positions: list[EvalPosition],
    *,
    sf_path: Path,
    nodes: int,
    blunder_reply_nodes: int,
    workers: int,
    cache_path: Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    move_positions = [p for p in positions if not p.target_resign and p.target_move]
    items = [(p.game_id, p.ply, p.fen, p.target_move) for p in move_positions]
    t0 = time.perf_counter()
    print(
        f"[forensics] annotating {len(items)} positions with SF19 @ {nodes} nodes on {workers} workers...",
        flush=True,
    )
    chunks: list[list[tuple[str, int, str, str]]] = [[] for _ in range(max(1, workers))]
    for idx, item in enumerate(items):
        chunks[idx % len(chunks)].append(item)

    all_rows: list[dict[str, Any]] = []
    if len(chunks) == 1:
        all_rows = _annotate_chunk(chunks[0], str(sf_path), nodes, blunder_reply_nodes, 32)
    else:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [
                pool.submit(_annotate_chunk, ch, str(sf_path), nodes, blunder_reply_nodes, 32)
                for ch in chunks
                if ch
            ]
            for fut in futs:
                all_rows.extend(fut.result())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    dt = time.perf_counter() - t0
    print(
        f"[forensics] annotated {len(all_rows)} positions in {dt:.1f}s ({len(all_rows)/max(dt,1e-6):.1f} pos/s) -> {cache_path}",
        flush=True,
    )
    return {(r["game_id"], int(r["ply"])): r for r in all_rows}


def load_cache(cache_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[(str(row["game_id"]), int(row["ply"]))] = row
    return out


def _elo_band(elo: int) -> str:
    if elo < 1200:
        return "under_1200"
    if elo < 1600:
        return "1200_1599"
    if elo < 2000:
        return "1600_1999"
    if elo < 2400:
        return "2000_2399"
    return "2400_plus"


def score_forensics_slice(
    positions: list[EvalPosition],
    predictions: list[Prediction],
    ann_map: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    human_classes: list[str] = []
    human_cpls_by_cls: dict[str, list[float]] = defaultdict(list)
    model_class_dists: list[dict[str, float]] = []
    pos_probs: list[dict[str, float]] = []
    pos_classes: list[dict[str, str]] = []
    pos_cpls: list[dict[str, float]] = []

    human_blunders = 0
    human_piece_drops = 0
    model_blunder_mass = 0.0
    model_piece_drop_mass = 0.0
    model_top1_blunders = 0
    model_top1_piece_drops = 0

    used_pos: list[EvalPosition] = []
    used_pred: list[Prediction] = []

    for pos, pred in zip(positions, predictions, strict=True):
        if pos.target_resign or not pos.target_move:
            continue
        ann = ann_map.get((pos.game_id, pos.ply))
        if ann is None:
            continue
        classes: dict[str, str] = ann["classes"]
        cpls: dict[str, float] = ann["cpls"]
        btypes: dict[str, str] = ann["blunder_types"]
        if pos.target_move not in classes:
            continue
        probs = validate_move_probs(pos.fen, pred.move_probs)
        used_pos.append(pos)
        used_pred.append(pred)

        h_cls = classes[pos.target_move]
        human_classes.append(h_cls)
        human_cpls_by_cls[h_cls].append(float(cpls[pos.target_move]))
        if h_cls == "blunder":
            human_blunders += 1
            if btypes.get(pos.target_move) == "piece_drop":
                human_piece_drops += 1

        model_class_dists.append(expected_class_distribution(probs, classes))
        pos_probs.append(probs)
        pos_classes.append(classes)
        pos_cpls.append(cpls)

        for uci, p in probs.items():
            if classes.get(uci) == "blunder":
                model_blunder_mass += p
                if btypes.get(uci) == "piece_drop":
                    model_piece_drop_mass += p

        top1_uci = max(probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if classes.get(top1_uci) == "blunder":
            model_top1_blunders += 1
            if btypes.get(top1_uci) == "piece_drop":
                model_top1_piece_drops += 1

    if not used_pos:
        return {"n_positions": 0}

    mhpd = mhpd_error(used_pos, used_pred, alpha=0.80)
    cl1 = class_l1_error(human_classes, model_class_dists)
    model_cpls = expected_cpls_by_class(pos_probs, pos_classes, pos_cpls)
    sev = severity_mae(human_cpls_by_cls, model_cpls)

    n = len(human_classes)
    human_dist = {c: human_classes.count(c) / n for c in MOVE_CLASSES}
    model_dist = {
        c: sum(d[c] for d in model_class_dists) / len(model_class_dists) for c in MOVE_CLASSES
    }
    human_cpl_means = {
        c: (sum(human_cpls_by_cls[c]) / len(human_cpls_by_cls[c]))
        for c in MOVE_CLASSES
        if human_cpls_by_cls[c]
    }

    return {
        "n_positions": n,
        "mhpd_80_abs_pp": round(mhpd.abs_error_pp, 3),
        "mhpd_80_signed_pp": round(mhpd.signed_error_pp, 3),
        "class_l1_pp": round(cl1, 3),
        "severity_mae_cp": round(sev, 2),
        "human_class_dist": {c: round(v, 4) for c, v in human_dist.items()},
        "model_class_dist": {c: round(v, 4) for c, v in model_dist.items()},
        "human_cpl_by_class": {c: round(v, 2) for c, v in human_cpl_means.items()},
        "model_cpl_by_class": {c: round(v, 2) for c, v in model_cpls.items()},
        "human_blunder_count": human_blunders,
        "human_piece_drop_share": (
            None if human_blunders == 0 else round(human_piece_drops / human_blunders, 4)
        ),
        "model_expected_blunder_rate": round(model_blunder_mass / n, 4),
        "model_expected_piece_drop_share": (
            None
            if model_blunder_mass <= 1e-9
            else round(model_piece_drop_mass / model_blunder_mass, 4)
        ),
        "model_top1_blunder_count": model_top1_blunders,
        "model_top1_piece_drop_share": (
            None
            if model_top1_blunders == 0
            else round(model_top1_piece_drops / model_top1_blunders, 4)
        ),
    }


def format_markdown(report: dict[str, Any]) -> str:
    models = report["models"]
    lines = [
        "# Phase 1 Error-Shape Forensics (Stockfish 19 MultiPV)",
        "",
        f"Annotated positions: `{report['n_annotated']}` (`nodes={report['sf_nodes']}`, post-cutoff `> {CUTOFF_MONTH}`).",
        "",
        "## Overall Error-Shape Metrics",
        "",
        "| model | n | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % | Human Blunder % | Model Piece-Drop Share | Human Piece-Drop Share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in models.items():
        ov = m["overall"]
        h_bl = ov["human_class_dist"]["blunder"] * 100.0
        m_bl = ov["model_class_dist"]["blunder"] * 100.0
        m_pd = "-" if ov["model_expected_piece_drop_share"] is None else f"{ov['model_expected_piece_drop_share']*100:.1f}%"
        h_pd = "-" if ov["human_piece_drop_share"] is None else f"{ov['human_piece_drop_share']*100:.1f}%"
        lines.append(
            f"| {name} | {ov['n_positions']} | {ov['mhpd_80_abs_pp']:.2f} | "
            f"{ov['class_l1_pp']:.2f} | {ov['severity_mae_cp']:.1f} | "
            f"{m_bl:.2f}% | {h_bl:.2f}% | {m_pd} | {h_pd} |"
        )

    first_model = next(iter(models.values()))["overall"]
    lines.extend([
        "",
        "## 6-Class Move Quality Distribution (%)",
        "",
        "| source | " + " | ".join(MOVE_CLASSES) + " |",
        "|---|" + "|".join("---:" for _ in MOVE_CLASSES) + "|",
        "| **human_empirical** | "
        + " | ".join(f"{first_model['human_class_dist'][c]*100:.2f}%" for c in MOVE_CLASSES)
        + " |",
    ])
    for name, m in models.items():
        md = m["overall"]["model_class_dist"]
        lines.append(f"| {name} | " + " | ".join(f"{md[c]*100:.2f}%" for c in MOVE_CLASSES) + " |")

    for axis, title in (
        ("clock_band", "Class L1 (pp) / Severity MAE (cp) by Clock Pressure"),
        ("think_band", "Class L1 (pp) / Severity MAE (cp) by Human Think Time"),
        ("elo_band", "Class L1 (pp) / Severity MAE (cp) by Rating Band"),
    ):
        buckets = sorted({b for m in models.values() for b in m["strata"].get(axis, {})})
        if not buckets:
            continue
        lines.extend(["", f"## {title}", ""])
        lines.append("| model | " + " | ".join(buckets) + " |")
        lines.append("|---|" + "|".join("---:" for _ in buckets) + "|")
        for name, m in models.items():
            cells = []
            for b in buckets:
                entry = m["strata"].get(axis, {}).get(b)
                if not entry or entry.get("n_positions", 0) == 0:
                    cells.append("-")
                else:
                    cells.append(f"{entry['class_l1_pp']:.2f} / {entry['severity_mae_cp']:.1f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SF19 error-shape forensics on Phase 1 predictions.")
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--stockfish", type=Path, default=Path.home() / ".cache/ponder/stockfish19/stockfish")
    p.add_argument("--nodes", type=int, default=40000)
    p.add_argument("--blunder-reply-nodes", type=int, default=15000)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--pred", action="append", default=[], help="model_name=path/to/preds.parquet")
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--annotate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    positions = read_positions_parquet(args.eval_parquet, cutoff=CUTOFF_MONTH)
    if args.cache.exists():
        ann_map = load_cache(args.cache)
        print(f"[forensics] loaded {len(ann_map)} cached SF19 annotations from {args.cache}", flush=True)
    else:
        ann_map = annotate_positions(
            positions,
            sf_path=args.stockfish,
            nodes=args.nodes,
            blunder_reply_nodes=args.blunder_reply_nodes,
            workers=args.workers,
            cache_path=args.cache,
        )

    if args.annotate_only or not args.pred:
        return 0

    pred_files: dict[str, Path] = {}
    for spec in args.pred:
        name, path_s = spec.split("=", 1)
        pred_files[name.strip()] = Path(path_s.strip())

    report: dict[str, Any] = {
        "n_annotated": len(ann_map),
        "sf_nodes": args.nodes,
        "models": {},
    }

    for name, path in sorted(pred_files.items()):
        pred_map = load_predictions_parquet(path)
        aligned_pos: list[EvalPosition] = []
        aligned_pred: list[Prediction] = []
        for pos in positions:
            pred = pred_map.get((pos.game_id, pos.ply))
            if pred is not None:
                aligned_pos.append(pos)
                aligned_pred.append(pred)
        overall = score_forensics_slice(aligned_pos, aligned_pred, ann_map)
        strata: dict[str, dict[str, Any]] = {}
        for axis, fn in (
            ("clock_band", lambda p: p.clock_band or "unknown"),
            ("think_band", lambda p: p.think_band or "unknown"),
            ("elo_band", lambda p: _elo_band(p.self_elo)),
        ):
            grouped_pos: dict[str, list[EvalPosition]] = defaultdict(list)
            grouped_pred: dict[str, list[Prediction]] = defaultdict(list)
            for p, pr in zip(aligned_pos, aligned_pred, strict=True):
                b = fn(p)
                grouped_pos[b].append(p)
                grouped_pred[b].append(pr)
            strata[axis] = {
                b: score_forensics_slice(grouped_pos[b], grouped_pred[b], ann_map)
                for b in sorted(grouped_pos)
            }
        report["models"][name] = {"overall": overall, "strata": strata}

    md = format_markdown(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
