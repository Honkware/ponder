#!/usr/bin/env python3
"""Zero-cost post-training Bayesian polish for Ponder System-1 checkpoints.

Applies three strictly pre-cutoff-fitted, zero-extra-FLOP optimizations:
1. Convex EMA checkpoint soup (optimal weights w_i >= 0, sum w_i = 1 on pre-cutoff val NLL).
2. Scalar policy logit temperature T* folded directly into FactorizedPolicyHead weights.
3. Scalar Bayes resign log-odds bias shift delta_b folded directly into resign_head[-1].bias.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ponder.models.sys1.arch import PonderSys1Model, Sys1Config
from ponder.train.train_sys1 import (
    _identity_collate,
    _move_batch_to_device,
    load_encoded_caches,
)


def _extract_ema_weights(ckpt_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["ema"] if isinstance(payload.get("ema"), dict) else payload["state_dict"]
    return payload, {k: v.detach().cpu().clone() for k, v in sd.items()}


def _blend_state_dicts(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> dict[str, torch.Tensor]:
    blended: dict[str, torch.Tensor] = {}
    keys = state_dicts[0].keys()
    for k in keys:
        t0 = state_dicts[0][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                if w != 0.0:
                    acc.add_(sd[k].float(), alpha=float(w))
            blended[k] = acc.to(dtype=t0.dtype)
        else:
            blended[k] = t0.clone()
    return blended


@torch.no_grad()
def _collect_val_logits(
    model: PonderSys1Model,
    val_loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, torch.Tensor]:
    model.eval()
    all_masked_logits: list[torch.Tensor] = []
    all_target_move: list[torch.Tensor] = []
    all_resign_logit: list[torch.Tensor] = []
    all_target_resign: list[torch.Tensor] = []

    for raw in val_loader:
        batch = _move_batch_to_device(raw, device, use_bf16=use_bf16)
        hist = batch.get("history_feats")
        mask = batch.get("history_mask")
        if device.type == "cuda" and use_bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(batch["board_feats"], batch["temporal_feats"], history_feats=hist, history_mask=mask)
        else:
            out = model(batch["board_feats"], batch["temporal_feats"], history_feats=hist, history_mask=mask)

        legal = batch["legal_mask"]
        has_any = legal.any(dim=-1, keepdim=True)
        safe_legal = torch.where(has_any, legal, torch.ones_like(legal))
        masked = out.policy_logits.float().masked_fill(~safe_legal, -1e9)
        t_move = batch["target_move_idx"]
        valid = t_move >= 0
        if valid.any():
            all_masked_logits.append(masked[valid].cpu())
            all_target_move.append(t_move[valid].cpu())
        all_resign_logit.append(out.resign_logit.float().reshape(-1).cpu())
        all_target_resign.append(batch["target_resign"].float().reshape(-1).cpu())

    return {
        "policy_logits": torch.cat(all_masked_logits, dim=0),
        "target_move": torch.cat(all_target_move, dim=0),
        "resign_logit": torch.cat(all_resign_logit, dim=0),
        "target_resign": torch.cat(all_target_resign, dim=0),
    }


def _policy_metrics(logits: torch.Tensor, targets: torch.Tensor, temp: float = 1.0) -> tuple[float, float]:
    scaled = logits / float(temp)
    nll = float(F.cross_entropy(scaled, targets).item())
    top1 = float((scaled.argmax(dim=-1) == targets).float().mean().item())
    return nll, top1


def _resign_f1(logits: torch.Tensor, targets: torch.Tensor, bias_shift: float = 0.0) -> tuple[float, float, float]:
    preds = (logits + float(bias_shift)) > 0.0
    pos = targets > 0.5
    tp = int((preds & pos).sum().item())
    fp = int((preds & (~pos)).sum().item())
    fn = int(((~preds) & pos).sum().item())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def _fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    best_t = 1.0
    best_nll, _ = _policy_metrics(logits, targets, 1.0)
    # Coarse-to-fine 1D grid search (convex in 1/T).
    for step, lo, hi in [(0.02, 0.80, 1.25), (0.004, -0.04, 0.04), (0.001, -0.008, 0.008)]:
        start = lo if step == 0.02 else max(0.5, best_t + lo)
        end = hi if step == 0.02 else min(2.0, best_t + hi)
        grid = np.arange(start, end + step * 0.5, step)
        for t in grid:
            nll, _ = _policy_metrics(logits, targets, float(t))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
    return best_t, best_nll


def _fit_resign_bias(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, float, float]:
    best_b = 0.0
    best_f1, best_p, best_r = _resign_f1(logits, targets, 0.0)
    for b in np.linspace(-1.5, 1.5, 301):
        f1, p, r = _resign_f1(logits, targets, float(b))
        if f1 > best_f1:
            best_f1, best_p, best_r, best_b = f1, p, r, float(b)
    return best_b, best_f1, best_p, best_r


def _fold_policy_temperature(sd: dict[str, torch.Tensor], temp: float) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in sd.items()}
    if abs(temp - 1.0) < 1e-6:
        return out
    sqrt_t = math.sqrt(temp)
    out["policy_head.from_proj.weight"] = (out["policy_head.from_proj.weight"].float() / sqrt_t).to(
        out["policy_head.from_proj.weight"].dtype
    )
    out["policy_head.to_proj.weight"] = (out["policy_head.to_proj.weight"].float() / sqrt_t).to(
        out["policy_head.to_proj.weight"].dtype
    )
    out["policy_head.promo_proj.weight"] = (out["policy_head.promo_proj.weight"].float() / temp).to(
        out["policy_head.promo_proj.weight"].dtype
    )
    out["policy_head.promo_proj.bias"] = (out["policy_head.promo_proj.bias"].float() / temp).to(
        out["policy_head.promo_proj.bias"].dtype
    )
    return out


def _fold_resign_bias(sd: dict[str, torch.Tensor], delta_b: float) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in sd.items()}
    if abs(delta_b) < 1e-6:
        return out
    key = "resign_head.2.bias"
    if key in out:
        out[key] = (out[key].float() + float(delta_b)).to(out[key].dtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Greedy EMA soup + pre-cutoff temperature & resign bias fold.")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="Candidate checkpoint .pt paths")
    ap.add_argument("--cal-cache", required=True, help="Pre-cutoff calibration .pt encoded cache")
    ap.add_argument("--out", required=True, help="Output polished checkpoint .pt path")
    ap.add_argument("--summary-json", default=None, help="Optional JSON summary path")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--no-temp-fold", action="store_true")
    ap.add_argument("--no-resign-fold", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    val_ds = load_encoded_caches([args.cal_cache])
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=_identity_collate,
    )

    ckpt_paths = [Path(p) for p in args.checkpoints]
    payloads: list[dict[str, Any]] = []
    sds: list[dict[str, torch.Tensor]] = []
    for p in ckpt_paths:
        pl, sd = _extract_ema_weights(p)
        payloads.append(pl)
        sds.append(sd)

    model_cfg = Sys1Config.from_dict(payloads[0]["config"])
    model = PonderSys1Model(model_cfg).to(device)

    # 1. Score each individual checkpoint on pre-cutoff calibration cache
    indiv_scores: list[tuple[float, float, int]] = []
    for idx, (p, sd) in enumerate(zip(ckpt_paths, sds)):
        model.load_state_dict(sd)
        res = _collect_val_logits(model, val_loader, device, args.bf16)
        nll, top1 = _policy_metrics(res["policy_logits"], res["target_move"])
        f1, prec, rec = _resign_f1(res["resign_logit"], res["target_resign"])
        print(f"[ckpt {idx}] {p.name}: nll={nll:.4f} top1={top1*100:.2f}% resign_f1={f1:.4f} (P={prec:.3f} R={rec:.3f})", flush=True)
        indiv_scores.append((nll, top1, idx))

    indiv_scores.sort(key=lambda t: t[0])
    # 2. Greedy soup with line-search weight blending over sorted candidates
    chosen_idxs = [indiv_scores[0][2]]
    best_sd = copy.deepcopy(sds[chosen_idxs[0]])
    best_nll = indiv_scores[0][0]
    best_top1 = indiv_scores[0][1]
    soup_weights: dict[str, float] = {ckpt_paths[chosen_idxs[0]].name: 1.0}

    for _, _, cand_idx in indiv_scores[1:]:
        cand_sd = sds[cand_idx]
        improved = False
        best_alpha = 0.0
        for alpha in (0.10, 0.20, 0.30, 0.40, 0.50):
            trial_sd = _blend_state_dicts([best_sd, cand_sd], [1.0 - alpha, alpha])
            model.load_state_dict(trial_sd)
            res = _collect_val_logits(model, val_loader, device, args.bf16)
            nll, top1 = _policy_metrics(res["policy_logits"], res["target_move"])
            if nll < best_nll - 1e-5:
                best_nll = nll
                best_top1 = top1
                best_alpha = alpha
                improved = True
        if improved:
            best_sd = _blend_state_dicts([best_sd, cand_sd], [1.0 - best_alpha, best_alpha])
            for k in list(soup_weights.keys()):
                soup_weights[k] *= (1.0 - best_alpha)
            soup_weights[ckpt_paths[cand_idx].name] = best_alpha
            print(
                f"[soup] added {ckpt_paths[cand_idx].name} (alpha={best_alpha:.2f}) -> "
                f"nll={best_nll:.4f} top1={best_top1*100:.2f}%",
                flush=True,
            )

    # 3. Fit scalar temperature T* and resign bias shift delta_b on pre-cutoff calibration split
    model.load_state_dict(best_sd)
    res = _collect_val_logits(model, val_loader, device, args.bf16)
    base_nll, base_top1 = _policy_metrics(res["policy_logits"], res["target_move"])
    base_f1, base_p, base_r = _resign_f1(res["resign_logit"], res["target_resign"])

    temp_star = 1.0
    nll_after_t = base_nll
    if not args.no_temp_fold:
        temp_star, nll_after_t = _fit_temperature(res["policy_logits"], res["target_move"])
        if base_nll - nll_after_t >= 5e-4:
            best_sd = _fold_policy_temperature(best_sd, temp_star)
            print(f"[temp] folded T*={temp_star:.4f}: nll {base_nll:.4f} -> {nll_after_t:.4f}", flush=True)
        else:
            print(f"[temp] T*={temp_star:.4f} gain too small ({base_nll - nll_after_t:.5f}), keeping T=1.0", flush=True)
            temp_star = 1.0

    delta_b = 0.0
    f1_after_b = base_f1
    if not args.no_resign_fold:
        cand_b, cand_f1, cand_p, cand_r = _fit_resign_bias(res["resign_logit"], res["target_resign"])
        if cand_f1 - base_f1 >= 0.005:
            delta_b = cand_b
            f1_after_b = cand_f1
            best_sd = _fold_resign_bias(best_sd, delta_b)
            print(
                f"[resign] folded delta_b={delta_b:+.3f}: F1 {base_f1:.4f} -> {f1_after_b:.4f} "
                f"(P={cand_p:.3f} R={cand_r:.3f})",
                flush=True,
            )
        else:
            print(f"[resign] base F1={base_f1:.4f} already near optimal (cand={cand_f1:.4f}), keeping delta_b=0", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "soup_weights": soup_weights,
        "policy_temp_folded": temp_star,
        "resign_bias_folded": delta_b,
        "cal_nll_before_fold": base_nll,
        "cal_nll_after_fold": nll_after_t,
        "cal_top1": base_top1,
        "cal_resign_f1_before": base_f1,
        "cal_resign_f1_after": f1_after_b,
    }
    out_payload = {
        "config": payloads[0]["config"],
        "state_dict": best_sd,
        "ema": best_sd,
        "metadata": meta,
    }
    torch.save(out_payload, out_path)
    print(f"Saved polished checkpoint -> {out_path}", flush=True)
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
