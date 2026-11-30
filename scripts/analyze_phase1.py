from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ponder.eval.forensics import mhpd_error
from ponder.eval.metrics import (
    EvalSummary,
    paired_cluster_ci,
    score_positions,
    stratify_scores,
    summarize_scores,
)
from ponder.schema import CUTOFF_MONTH, EvalPosition, Prediction, read_positions_parquet


def load_predictions_parquet(path: str | Path) -> dict[tuple[str, int], Prediction]:
    table = pq.read_table(path)
    out: dict[tuple[str, int], Prediction] = {}
    for row in table.to_pylist():
        moves = row.get("legal_moves") or []
        probs = row.get("legal_probs") or []
        move_probs = {str(m): float(p) for m, p in zip(moves, probs, strict=True)}
        wdl = None
        if row.get("wdl_win") is not None and row.get("wdl_draw") is not None and row.get("wdl_loss") is not None:
            wdl = (float(row["wdl_win"]), float(row["wdl_draw"]), float(row["wdl_loss"]))
        think_s = None if row.get("think_s") is None else float(row["think_s"])
        resign_p = None if row.get("resign_prob") is None else float(row["resign_prob"])
        out[(str(row["game_id"]), int(row["ply"]))] = Prediction(
            move_probs=move_probs,
            wdl=wdl,
            think_s=think_s,
            resign_prob=resign_p,
        )
    return out


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100.0:.2f}%"


def _fmt_f(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _summary_row(name: str, s: EvalSummary, mhpd: float | None) -> str:
    return (
        f"| {name} | {s.n_move_positions} | {_fmt_pct(s.top1)} | {_fmt_pct(s.top5)} | "
        f"{_fmt_f(s.nll, 4)} | {_fmt_f(mhpd, 2)} | {_fmt_f(s.wdl_brier, 4)} | "
        f"{_fmt_f(s.wdl_auc, 3)} | {_fmt_f(s.think_mae, 2)} | {_fmt_f(s.resign_f1, 3)} |"
    )


def analyze_models(
    positions: list[EvalPosition],
    pred_files: dict[str, Path],
    *,
    anchor_models: tuple[str, ...] = ("maia3_79m_raw", "allie_2_1_raw"),
    seed: int = 42,
) -> tuple[dict[str, Any], str]:
    report: dict[str, Any] = {
        "n_positions": len(positions),
        "models": {},
        "paired_vs_anchors": {},
    }
    scored_by_model: dict[str, dict[tuple[str, int], Any]] = {}
    pos_index = {(p.game_id, p.ply): p for p in positions}

    for name, path in sorted(pred_files.items()):
        pred_map = load_predictions_parquet(path)
        aligned_pos: list[EvalPosition] = []
        aligned_pred: list[Prediction] = []
        for pos in positions:
            key = (pos.game_id, pos.ply)
            pred = pred_map.get(key)
            if pred is not None:
                aligned_pos.append(pos)
                aligned_pred.append(pred)
        if not aligned_pos:
            continue

        scores = score_positions(aligned_pos, aligned_pred)
        overall = summarize_scores(scores)
        strata = stratify_scores(aligned_pos, scores)
        move_pos = [p for p in aligned_pos if not p.target_resign]
        move_pred = [pr for p, pr in zip(aligned_pos, aligned_pred, strict=True) if not p.target_resign]
        mhpd = mhpd_error(move_pos, move_pred, alpha=0.80) if move_pos else None

        scored_by_model[name] = {
            (p.game_id, p.ply): sc for p, sc in zip(aligned_pos, scores, strict=True)
        }
        report["models"][name] = {
            "n_scored": len(aligned_pos),
            "overall": overall.to_dict(),
            "mhpd_err_80_pp": None if mhpd is None else mhpd.abs_error_pp,
            "mhpd_signed_80_pp": None if mhpd is None else mhpd.signed_error_pp,
            "strata": {
                axis: {k: v.to_dict() for k, v in buckets.items()}
                for axis, buckets in strata.items()
            },
        }

    for anchor in anchor_models:
        if anchor not in scored_by_model:
            continue
        anchor_map = scored_by_model[anchor]
        report["paired_vs_anchors"][anchor] = {}
        for name, m_map in sorted(scored_by_model.items()):
            if name == anchor:
                continue
            shared_keys = [k for k in pos_index if k in anchor_map and k in m_map]
            if not shared_keys:
                continue
            a_scores = [anchor_map[k] for k in shared_keys]
            b_scores = [m_map[k] for k in shared_keys]
            # paired_cluster_ci(b, a) computes (model - anchor)
            top1_ci = paired_cluster_ci(b_scores, a_scores, metric="top1", n_boot=500, seed=seed)
            nll_ci = paired_cluster_ci(b_scores, a_scores, metric="nll", n_boot=500, seed=seed)
            report["paired_vs_anchors"][anchor][name] = {
                "n_shared": len(shared_keys),
                "top1_delta": {"mean": top1_ci.mean, "lo": top1_ci.lo, "hi": top1_ci.hi},
                "nll_delta": {"mean": nll_ci.mean, "lo": nll_ci.lo, "hi": nll_ci.hi},
            }

    lines = [
        "# Phase 1 Post-Cutoff Benchmark Leaderboard",
        "",
        f"Evaluated positions: `{len(positions)}` (strictly post-cutoff `> {CUTOFF_MONTH}`).",
        "",
        "## Overall",
        "",
        "| model | n_move | top-1 | top-5 | NLL | mHPD-80 (pp) | WDL Brier | WDL AUC | think MAE (s) | resign F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["models"].items():
        s = EvalSummary(**m["overall"])
        lines.append(_summary_row(name, s, m["mhpd_err_80_pp"]))

    for axis, title in (
        ("speed", "By Time Control"),
        ("clock_band", "By Clock Pressure"),
        ("think_band", "By Human Think Time"),
        ("phase", "By Game Phase"),
    ):
        buckets = sorted(
            {b for m in report["models"].values() for b in m["strata"].get(axis, {})}
        )
        if not buckets:
            continue
        lines.extend(["", f"## {title} (Top-1 / NLL)", ""])
        header = "| model | " + " | ".join(buckets) + " |"
        sep = "|---|" + "|".join("---:" for _ in buckets) + "|"
        lines.extend([header, sep])
        for name, m in report["models"].items():
            cells = []
            axis_map = m["strata"].get(axis, {})
            for b in buckets:
                entry = axis_map.get(b)
                if entry is None or entry["n_move_positions"] == 0:
                    cells.append("-")
                else:
                    cells.append(f"{entry['top1'] * 100.0:.2f}% / {entry['nll']:.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    if report["paired_vs_anchors"]:
        lines.extend(["", "## Paired Game-Clustered 95% CIs (model minus anchor)", ""])
        for anchor, comps in report["paired_vs_anchors"].items():
            if not comps:
                continue
            lines.append(f"### vs `{anchor}`")
            lines.append("")
            lines.append("| model | n_shared | delta top-1 (pp, 95% CI) | delta NLL (nats, 95% CI) |")
            lines.append("|---|---:|---:|---:|")
            for name, c in comps.items():
                t = c["top1_delta"]
                n = c["nll_delta"]
                lines.append(
                    f"| {name} | {c['n_shared']} | "
                    f"{t['mean'] * 100.0:+.2f} [{t['lo'] * 100.0:+.2f}, {t['hi'] * 100.0:+.2f}] | "
                    f"{n['mean']:+.4f} [{n['lo']:+.4f}, {n['hi']:+.4f}] |"
                )
            lines.append("")

    return report, "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Phase 1 prediction Parquets into leaderboard.")
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--preds-dir", type=Path, required=True)
    p.add_argument("--out-md", type=Path, default=Path("results/phase1/leaderboard.md"))
    p.add_argument("--out-json", type=Path, default=Path("results/phase1/leaderboard.json"))
    p.add_argument("--cutoff", default=CUTOFF_MONTH)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cutoff = None if str(args.cutoff).lower() == "none" else str(args.cutoff)
    positions = read_positions_parquet(args.eval_parquet, cutoff=cutoff)
    pred_files: dict[str, Path] = {}
    for pq_file in sorted(args.preds_dir.glob("preds_*.parquet")):
        model_name = pq_file.stem.removeprefix("preds_")
        pred_files[model_name] = pq_file
    if not pred_files:
        raise FileNotFoundError(f"no preds_*.parquet files found in {args.preds_dir}")

    report, md = analyze_models(positions, pred_files)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
