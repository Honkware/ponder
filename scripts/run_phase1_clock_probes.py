from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.common import default_device, read_hf_token
from ponder.eval.adapters.base import available_adapters, load_adapter
from ponder.eval.forensics import inject_clock, permute_clocks
from ponder.eval.metrics import score_positions, summarize_scores, validate_move_probs
from ponder.schema import CUTOFF_MONTH, EvalPosition, Prediction, read_positions_parquet


def _js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    js = 0.0
    for k in keys:
        pk = max(float(p.get(k, 0.0)), 0.0)
        qk = max(float(q.get(k, 0.0)), 0.0)
        mk = 0.5 * (pk + qk)
        if mk <= 0.0:
            continue
        if pk > 0.0:
            js += 0.5 * pk * math.log(pk / mk)
        if qk > 0.0:
            js += 0.5 * qk * math.log(qk / mk)
    return js


def _compare_preds(
    positions: list[EvalPosition],
    base_preds: list[Prediction],
    alt_preds: list[Prediction],
) -> dict[str, float]:
    js_vals: list[float] = []
    flips = 0
    think_diffs: list[float] = []
    for pos, bp, ap in zip(positions, base_preds, alt_preds, strict=True):
        if pos.target_resign or not pos.target_move:
            continue
        p = validate_move_probs(pos.fen, bp.move_probs)
        q = validate_move_probs(pos.fen, ap.move_probs)
        js_vals.append(_js_divergence(p, q))
        top_p = max(p.items(), key=lambda kv: (kv[1], kv[0]))[0]
        top_q = max(q.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if top_p != top_q:
            flips += 1
        if bp.think_s is not None and ap.think_s is not None:
            think_diffs.append(ap.think_s - bp.think_s)
    n = max(1, len(js_vals))
    return {
        "n_move": len(js_vals),
        "mean_js_nats": round(float(np.mean(js_vals)), 5) if js_vals else 0.0,
        "top1_flip_rate": round(flips / n, 4),
        "mean_think_delta_s": round(float(np.mean(think_diffs)), 3) if think_diffs else 0.0,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run counterfactual clock sensitivity probes.")
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--models", required=True, help="Comma-separated adapter names")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    all_pos = [
        p
        for p in read_positions_parquet(args.eval_parquet, cutoff=CUTOFF_MONTH)
        if not p.target_resign and p.target_move and p.self_clock_before is not None
    ]
    rng = np.random.default_rng(args.seed)
    if len(all_pos) > args.limit:
        idx = sorted(rng.choice(len(all_pos), size=args.limit, replace=False).tolist())
        positions = [all_pos[i] for i in idx]
    else:
        positions = all_pos

    pos_hi = inject_clock(positions, frac=0.90)
    pos_lo = inject_clock(positions, frac=0.05)
    pos_perm = permute_clocks(positions, seed=args.seed)

    device = args.device or default_device()
    hf_token = read_hf_token()
    results: dict[str, Any] = {"n_positions": len(positions), "models": {}}

    for spec in [m.strip() for m in args.models.split(",") if m.strip()]:
        if "=" in spec:
            name, ckpt_str = spec.split("=", 1)
            label = Path(ckpt_str).parent.name or name
        else:
            name, ckpt_str, label = spec, None, spec
        if name not in available_adapters():
            raise ValueError(f"unknown adapter {name!r}")
        kwargs: dict[str, Any] = {}
        if name.startswith(("allie_", "maia3_", "temporal_", "otter")) and hf_token:
            kwargs["token"] = hf_token
        if name == "ponder_sys1" and ckpt_str:
            kwargs["checkpoint_path"] = Path(ckpt_str)
        adapter = load_adapter(name, device=device, **kwargs)
        try:
            pred_orig = adapter.predict_batch(positions)
            pred_hi = adapter.predict_batch(pos_hi)
            pred_lo = adapter.predict_batch(pos_lo)
            pred_perm = adapter.predict_batch(pos_perm)
        finally:
            if hasattr(adapter, "close"):
                adapter.close()
            del adapter
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        orig_sum = summarize_scores(score_positions(positions, pred_orig))
        perm_sum = summarize_scores(score_positions(positions, pred_perm))
        results["models"][label] = {
            "orig_nll": round(orig_sum.nll or 0.0, 4),
            "perm_nll": round(perm_sum.nll or 0.0, 4),
            "perm_nll_penalty": round((perm_sum.nll or 0.0) - (orig_sum.nll or 0.0), 5),
            "orig_top1": round(orig_sum.top1 or 0.0, 4),
            "perm_top1": round(perm_sum.top1 or 0.0, 4),
            "hi90_vs_lo05": _compare_preds(positions, pred_hi, pred_lo),
            "orig_vs_perm": _compare_preds(positions, pred_orig, pred_perm),
        }
        print(f"[clock_probes] {label}: {json.dumps(results['models'][label])}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
