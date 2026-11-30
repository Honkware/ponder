from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ponder.eval.adapters.sys2_wrapper import hpd_elo_band
from ponder.eval.forensics import (
    class_l1_error,
    expected_class_distribution,
    expected_cpls_by_class,
    mhpd_error,
    severity_mae,
)
from ponder.eval.metrics import (
    paired_cluster_ci,
    score_positions,
    stratify_scores,
    summarize_scores,
)
from ponder.models.sys2.features import HORIZONS, MAX_CANDIDATES, apply_horizon_mask
from ponder.models.sys2.hpd_proj import HpdInfoProjector, HpdSample, build_hpd_features
from ponder.models.sys2.reranker import PonderSys2Reranker, bounded_think_time
from ponder.schema import EvalPosition, Prediction, coarse_speed, read_positions_parquet
from ponder.train.annotate_sys2 import load_sys2_dataset
from scripts.analyze_phase1 import load_predictions_parquet


HORIZON_MODES: dict[str, tuple[bool, bool, bool, bool]] = {
    "h0_zero_search": (False, False, False, False),
    "h1_160n": (True, False, False, False),
    "h2_1600n": (True, True, False, False),
    "h3_16000n": (True, True, True, False),
    "h4_60000n": (True, True, True, True),
}


def _build_hpd_samples_from_sys2(
    ds,
    probs_matrix: np.ndarray,
) -> list[HpdSample]:
    samples: list[HpdSample] = []
    n = len(ds)
    for i in range(n):
        t_idx = int(ds.target_idx[i])
        if t_idx < 0:
            continue
        k = int(ds.cand_mask[i].sum())
        if k <= 1 or t_idx >= k:
            continue
        moves = list(ds.candidate_moves[i][:k])
        classes_row = ds.move_classes[i]
        cpls_row = ds.cpls[i]
        btypes_row = ds.blunder_types[i]
        if classes_row is None or cpls_row is None:
            continue
        q = probs_matrix[i, :k].astype(np.float64)
        q_sum = float(q.sum())
        if q_sum <= 0.0:
            continue
        q = q / q_sum
        # Deepest horizon wp_drop is stored at cand_feats[i, :k, 16 + 3*4 + 1] = index 29
        wp_drops_arr = ds.cand_feats[i, :k, 29]
        move_classes = {m: (classes_row[j] or "good") for j, m in enumerate(moves)}
        wp_drops = {m: float(max(0.0, wp_drops_arr[j])) for j, m in enumerate(moves)}
        cpls = {m: float(max(0.0, cpls_row[j])) for j, m in enumerate(moves)}
        piece_drops = {
            m: (btypes_row is not None and j < len(btypes_row) and btypes_row[j] == "piece_drop")
            for j, m in enumerate(moves)
        }
        phi = build_hpd_features(moves, q, move_classes, wp_drops, cpls, piece_drops)
        meta = ds.metadata[i]
        samples.append(
            HpdSample(
                prior_probs=q,
                features=phi,
                target_idx=t_idx,
                move_classes=tuple(move_classes[m] for m in moves),
                cpls=tuple(cpls[m] for m in moves),
                elo_band=hpd_elo_band(int(meta["self_elo"])),
                speed_group=coarse_speed(str(meta["speed"])),
            )
        )
    return samples


def infer_sys2_probs(
    model: PonderSys2Reranker,
    ds,
    *,
    keep_horizons: tuple[bool, bool, bool, bool],
    device: str = "cpu",
    batch_size: int = 512,
    style_vecs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = model.to(device).eval()
    n = len(ds)
    probs_out = np.zeros((n, MAX_CANDIDATES), dtype=np.float32)
    wdl_out = np.zeros((n, 3), dtype=np.float32)
    log_scale_out = np.zeros((n,), dtype=np.float32)
    budget_out = np.zeros((n,), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            cf, ctx = apply_horizon_mask(
                ds.cand_feats[start:end],
                ds.ctx_feats[start:end],
                keep_horizons,
            )
            cm = ds.cand_mask[start:end]
            pr = ds.prior_probs[start:end]
            pwdl = np.array(
                [
                    (m.get("pred_wdl") if m.get("pred_wdl") is not None else [0.33, 0.34, 0.33])
                    for m in ds.metadata[start:end]
                ],
                dtype=np.float32,
            )
            sty_t = (
                None
                if style_vecs is None
                else torch.from_numpy(style_vecs[start:end].astype(np.float32)).to(device)
            )
            out = model(
                torch.from_numpy(cf).to(device),
                torch.from_numpy(cm).to(device),
                torch.from_numpy(pr.astype(np.float32)).to(device),
                torch.from_numpy(ctx).to(device),
                style_vec=sty_t,
                prior_wdl=torch.from_numpy(pwdl).to(device),
            )
            probs_out[start:end] = out.probs.cpu().numpy()
            wdl_out[start:end] = out.wdl_probs.cpu().numpy()
            log_scale_out[start:end] = out.log_scale.cpu().numpy()
            budget_out[start:end] = out.budget_frac_logit.cpu().numpy()

    return probs_out, wdl_out, log_scale_out, budget_out


def build_predictions_from_sys2(
    positions: list[EvalPosition],
    base_preds_map: dict[tuple[str, int], Prediction],
    ds,
    probs_mat: np.ndarray,
    wdl_mat: np.ndarray,
    log_scale: np.ndarray,
    budget_logit: np.ndarray,
    *,
    hpd: HpdInfoProjector | None = None,
) -> list[Prediction]:
    ds_index = {(str(m["game_id"]), int(m["ply"])): idx for idx, m in enumerate(ds.metadata)}
    out: list[Prediction] = []
    for pos in positions:
        key = (pos.game_id, pos.ply)
        base_pred = base_preds_map[key]
        idx = ds_index.get(key)
        if idx is None or pos.target_resign or not pos.target_move:
            out.append(base_pred)
            continue

        k = int(ds.cand_mask[idx].sum())
        moves = list(ds.candidate_moves[idx][:k])
        p_k = probs_mat[idx, :k].astype(np.float64)
        p_sum = float(p_k.sum())
        if p_sum > 0.0:
            p_k = p_k / p_sum

        if hpd is not None and ds.move_classes[idx] is not None and ds.cpls[idx] is not None:
            classes_row = ds.move_classes[idx]
            cpls_row = ds.cpls[idx]
            btypes_row = ds.blunder_types[idx]
            wp_drops_arr = ds.cand_feats[idx, :k, 29]
            move_classes = {m: (classes_row[j] or "good") for j, m in enumerate(moves)}
            wp_drops = {m: float(max(0.0, wp_drops_arr[j])) for j, m in enumerate(moves)}
            cpls = {m: float(max(0.0, cpls_row[j])) for j, m in enumerate(moves)}
            piece_drops = {
                m: (btypes_row is not None and j < len(btypes_row) and btypes_row[j] == "piece_drop")
                for j, m in enumerate(moves)
            }
            phi = build_hpd_features(moves, p_k, move_classes, wp_drops, cpls, piece_drops)
            p_k = hpd.project_array(
                p_k,
                phi,
                elo_band=hpd_elo_band(pos.self_elo),
                speed_group=coarse_speed(pos.speed),
            )

        top_set = set(moves)
        tail_mass = sum(float(p) for m, p in base_pred.move_probs.items() if m not in top_set)
        scale_top = max(0.0, 1.0 - tail_mass)
        merged: dict[str, float] = {m: float(p) * scale_top for m, p in zip(moves, p_k, strict=True)}
        for m, p in base_pred.move_probs.items():
            if m not in top_set:
                merged[m] = float(p)
        tot = sum(merged.values())
        if tot > 0.0:
            merged = {m: p / tot for m, p in merged.items()}

        wdl = (
            (float(wdl_mat[idx, 0]), float(wdl_mat[idx, 1]), float(wdl_mat[idx, 2]))
            if base_pred.wdl is not None
            else None
        )
        think_s = base_pred.think_s
        if think_s is not None and pos.self_clock_before is not None:
            think_s = float(
                bounded_think_time(
                    float(think_s),
                    float(log_scale[idx]),
                    float(budget_logit[idx]),
                    float(pos.self_clock_before),
                    int(pos.tc_inc),
                )
            )
        out.append(
            Prediction(
                move_probs=merged,
                wdl=wdl,
                think_s=think_s,
                resign_prob=base_pred.resign_prob,
            )
        )
    return out


def write_predictions_parquet(
    positions: list[EvalPosition],
    preds: list[Prediction],
    path: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    for pos, pred in zip(positions, preds, strict=True):
        ordered = sorted(pred.move_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        rows.append(
            {
                "game_id": pos.game_id,
                "ply": pos.ply,
                "legal_moves": [m for m, _ in ordered],
                "legal_probs": [float(p) for _, p in ordered],
                "wdl_win": None if pred.wdl is None else float(pred.wdl[0]),
                "wdl_draw": None if pred.wdl is None else float(pred.wdl[1]),
                "wdl_loss": None if pred.wdl is None else float(pred.wdl[2]),
                "think_s": None if pred.think_s is None else float(pred.think_s),
                "resign_prob": None if pred.resign_prob is None else float(pred.resign_prob),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Phase 2 System-2 reranker and HPD projector.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--base-preds-parquet", type=Path, required=True)
    p.add_argument("--sys2-eval-parquet", type=Path, required=True)
    p.add_argument("--hpd-fit-sys2-parquet", type=Path, default=None, help="Strictly pre-cutoff Sys2 val shard for fitting HpdInfoProjector")
    p.add_argument("--hpd-in-json", type=Path, default=None)
    p.add_argument("--hpd-out-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--label", default="sys2")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cutoff", default="2026-08")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cutoff = None if str(args.cutoff).lower() == "none" else str(args.cutoff)
    positions = read_positions_parquet(args.eval_parquet, cutoff=cutoff)
    base_map = load_predictions_parquet(args.base_preds_parquet)
    aligned_pos = [p for p in positions if (p.game_id, p.ply) in base_map]
    base_preds = [base_map[(p.game_id, p.ply)] for p in aligned_pos]

    model = PonderSys2Reranker.load_checkpoint(args.checkpoint, map_location=args.device)
    eval_ds = load_sys2_dataset(args.sys2_eval_parquet)

    hpd: HpdInfoProjector | None = None
    if args.hpd_in_json is not None and args.hpd_in_json.exists():
        hpd = HpdInfoProjector.load(args.hpd_in_json)
    elif args.hpd_fit_sys2_parquet is not None:
        fit_ds = load_sys2_dataset(args.hpd_fit_sys2_parquet)
        # Enforce strict pre-cutoff on HPD fit shard.
        if cutoff is not None:
            bad_months = {m["month"] for m in fit_ds.metadata if str(m["month"]) > cutoff}
            if bad_months:
                raise ValueError(f"HPD fit shard contains post-cutoff months {bad_months}; must be <= {cutoff}")
        fit_probs, _, _, _ = infer_sys2_probs(
            model, fit_ds, keep_horizons=(True, True, True, True), device=args.device
        )
        fit_samples = _build_hpd_samples_from_sys2(fit_ds, fit_probs)
        hpd = HpdInfoProjector(l2_reg=0.05, hpd_weight=25.0, min_cohort_size=250)
        fit_report = hpd.fit(fit_samples)
        print(f"[eval_sys2] fitted HpdInfoProjector on {len(fit_samples)} pre-cutoff samples ({len(hpd.cohort_thetas)} cohorts)", flush=True)
        if args.hpd_out_json is not None:
            args.hpd_out_json.parent.mkdir(parents=True, exist_ok=True)
            hpd.save(args.hpd_out_json)

    base_scores = score_positions(aligned_pos, base_preds)
    base_summary = summarize_scores(base_scores)
    base_strata = stratify_scores(aligned_pos, base_scores)
    move_pos = [p for p in aligned_pos if not p.target_resign]
    base_move_preds = [pr for p, pr in zip(aligned_pos, base_preds, strict=True) if not p.target_resign]
    base_mhpd = mhpd_error(move_pos, base_move_preds, alpha=0.80)

    report: dict[str, Any] = {
        "label": args.label,
        "n_positions": len(aligned_pos),
        "baseline": {
            "overall": base_summary.to_dict(),
            "mhpd_80_abs_pp": base_mhpd.abs_error_pp,
            "gt_7s": base_strata.get("think_band", {}).get("gt_7s").to_dict()
            if "gt_7s" in base_strata.get("think_band", {})
            else None,
        },
        "variants": {},
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode_name, keep_mask in HORIZON_MODES.items():
        probs_m, wdl_m, ls_m, bud_m = infer_sys2_probs(
            model, eval_ds, keep_horizons=keep_mask, device=args.device
        )
        variants = [(mode_name, None)]
        if hpd is not None and mode_name == "h4_60000n":
            variants.append((f"{mode_name}_hpd", hpd))

        for vname, hpd_obj in variants:
            preds_v = build_predictions_from_sys2(
                aligned_pos, base_map, eval_ds, probs_m, wdl_m, ls_m, bud_m, hpd=hpd_obj
            )
            scores_v = score_positions(aligned_pos, preds_v)
            ov = summarize_scores(scores_v)
            st = stratify_scores(aligned_pos, scores_v)
            v_move_preds = [pr for p, pr in zip(aligned_pos, preds_v, strict=True) if not p.target_resign]
            v_mhpd = mhpd_error(move_pos, v_move_preds, alpha=0.80)
            top1_ci = paired_cluster_ci(scores_v, base_scores, metric="top1", n_boot=500, seed=42)
            nll_ci = paired_cluster_ci(scores_v, base_scores, metric="nll", n_boot=500, seed=42)

            gt7_idx = [i for i, p in enumerate(aligned_pos) if p.think_band == "gt_7s" and not p.target_resign]
            gt7_ci = None
            if len(gt7_idx) >= 20:
                gt7_t1 = paired_cluster_ci(
                    [scores_v[i] for i in gt7_idx], [base_scores[i] for i in gt7_idx], metric="top1", n_boot=500, seed=42
                )
                gt7_nll = paired_cluster_ci(
                    [scores_v[i] for i in gt7_idx], [base_scores[i] for i in gt7_idx], metric="nll", n_boot=500, seed=42
                )
                gt7_ci = {
                    "n": len(gt7_idx),
                    "top1_delta": {"mean": gt7_t1.mean, "lo": gt7_t1.lo, "hi": gt7_t1.hi},
                    "nll_delta": {"mean": gt7_nll.mean, "lo": gt7_nll.lo, "hi": gt7_nll.hi},
                }

            report["variants"][vname] = {
                "overall": ov.to_dict(),
                "mhpd_80_abs_pp": v_mhpd.abs_error_pp,
                "delta_vs_base_top1": {"mean": top1_ci.mean, "lo": top1_ci.lo, "hi": top1_ci.hi},
                "delta_vs_base_nll": {"mean": nll_ci.mean, "lo": nll_ci.lo, "hi": nll_ci.hi},
                "gt_7s": st.get("think_band", {}).get("gt_7s").to_dict()
                if "gt_7s" in st.get("think_band", {})
                else None,
                "gt_7s_delta_vs_base": gt7_ci,
            }
            if mode_name in ("h0_zero_search", "h3_16000n", "h4_60000n"):
                write_predictions_parquet(
                    aligned_pos, preds_v, args.out_dir / f"preds_{args.label}_{vname}.parquet"
                )
            print(
                f"[eval_sys2] {args.label}:{vname:18s} top1={ov.top1*100:.2f}% ({top1_ci.mean*100:+.2f} pp) "
                f"nll={ov.nll:.4f} ({nll_ci.mean:+.4f}) mhpd80={v_mhpd.abs_error_pp:.2f} "
                f"gt7_top1={(st['think_band']['gt_7s'].top1*100 if 'gt_7s' in st.get('think_band', {}) else 0.0):.2f}%",
                flush=True,
            )

    out_json = args.out_dir / f"eval_{args.label}.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
