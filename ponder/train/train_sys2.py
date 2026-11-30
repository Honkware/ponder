from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ponder.models.sys2.reranker import (
    CAND_CROSS_HORIZON_OFFSET,
    CAND_FEAT_DIM,
    CAND_HORIZON_DIM,
    CAND_STATIC_DIM,
    CTX_FEAT_DIM,
    CTX_HORIZON_OFFSET,
    MAX_CANDIDATES,
    NUM_HORIZONS,
    STYLE_DIM,
    PonderSys2Reranker,
    Sys2RerankerConfig,
    bounded_think_time,
)


@dataclass(slots=True, frozen=True)
class TrainSys2Config:
    epochs: int = 12
    batch_size: int = 128
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    horizon_drop_prob: float = 0.25
    val_frac: float = 0.10
    wdl_loss_weight: float = 0.25
    think_loss_weight: float = 0.10
    think_huber_delta: float = 2.0
    delta_l2_weight: float = 1e-3
    seed: int = 0
    num_workers: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not (0.0 <= self.horizon_drop_prob <= 1.0):
            raise ValueError(
                f"horizon_drop_prob must lie in [0, 1], got {self.horizon_drop_prob}"
            )
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError(f"val_frac must lie in (0, 1), got {self.val_frac}")
        if self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}")


def _recompute_cross_horizon_features(
    cand_out: torch.Tensor,
    ctx_out: torch.Tensor,
) -> None:
    """Recompute cand_feats[..., 32:36] from surviving horizons in ctx_feats[..., 28:32]."""
    eff_has = ctx_out[..., CTX_HORIZON_OFFSET:CTX_FEAT_DIM] > 0.5
    valid_cand = (cand_out[..., :CAND_STATIC_DIM] != 0.0).any(dim=-1)
    flips = torch.zeros(cand_out.shape[:-2], dtype=cand_out.dtype, device=cand_out.device)

    for pair_idx in range(NUM_HORIZONS - 1):
        both = eff_has[..., pair_idx] & eff_has[..., pair_idx + 1]
        wp_a = cand_out[..., CAND_STATIC_DIM + CAND_HORIZON_DIM * pair_idx]
        wp_b = cand_out[..., CAND_STATIC_DIM + CAND_HORIZON_DIM * (pair_idx + 1)]
        cand_out[..., CAND_CROSS_HORIZON_OFFSET + pair_idx] = torch.where(
            both.unsqueeze(-1) & valid_cand,
            wp_b - wp_a,
            torch.zeros_like(wp_a),
        )
        best_a = cand_out[..., CAND_STATIC_DIM + CAND_HORIZON_DIM * pair_idx + 3]
        best_b = cand_out[..., CAND_STATIC_DIM + CAND_HORIZON_DIM * (pair_idx + 1) + 3]
        changed = ((best_b - best_a).abs() > 0.5).any(dim=-1)
        flips = flips + (both & changed).to(dtype=cand_out.dtype)

    cand_out[..., CAND_FEAT_DIM - 1] = torch.where(
        valid_cand,
        (flips / 3.0).unsqueeze(-1),
        torch.zeros_like(cand_out[..., CAND_FEAT_DIM - 1]),
    )


def drop_horizons(
    cand_feats: torch.Tensor,
    ctx_feats: torch.Tensor,
    keep_horizons: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically keep only the first `keep_horizons` (0..4) search horizons."""
    if not (0 <= keep_horizons <= NUM_HORIZONS):
        raise ValueError(f"keep_horizons must lie in [0, {NUM_HORIZONS}], got {keep_horizons}")
    if keep_horizons == NUM_HORIZONS:
        return cand_feats, ctx_feats

    cand_out = cand_feats.clone()
    ctx_out = ctx_feats.clone()
    cand_start = CAND_STATIC_DIM + keep_horizons * CAND_HORIZON_DIM
    ctx_start = CTX_HORIZON_OFFSET + keep_horizons
    cand_out[..., cand_start:CAND_CROSS_HORIZON_OFFSET] = 0.0
    ctx_out[..., ctx_start:CTX_FEAT_DIM] = 0.0
    _recompute_cross_horizon_features(cand_out, ctx_out)
    return cand_out, ctx_out


def apply_horizon_dropout(
    cand_feats: torch.Tensor,
    ctx_feats: torch.Tensor,
    drop_prob: float,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly truncate search horizons per sample so one model serves 0..60k nodes.

    When triggered on sample b, uniformly chooses keep_horizons in {0, 1, 2, 3}:
      3 -> drop h3 (16k nodes)
      2 -> drop h2..h3 (1.6k nodes)
      1 -> drop h1..h3 (160 nodes)
      0 -> drop h0..h3 (0 nodes / zero-search fallback)
    """
    if drop_prob <= 0.0:
        return cand_feats, ctx_feats

    batch_size = cand_feats.shape[0]
    device = cand_feats.device
    trigger = torch.rand((batch_size,), device=device, generator=generator) < drop_prob
    if not bool(trigger.any()):
        return cand_feats, ctx_feats

    sampled_keep = torch.randint(
        0, NUM_HORIZONS, (batch_size,), device=device, generator=generator
    )
    keep = torch.where(trigger, sampled_keep, torch.full_like(sampled_keep, NUM_HORIZONS))

    cand_out = cand_feats.clone()
    ctx_out = ctx_feats.clone()
    for h in range(NUM_HORIZONS):
        drop_h = keep <= h
        if bool(drop_h.any()):
            c0 = CAND_STATIC_DIM + h * CAND_HORIZON_DIM
            c1 = c0 + CAND_HORIZON_DIM
            cand_out[drop_h, :, c0:c1] = 0.0
            ctx_out[drop_h, CTX_HORIZON_OFFSET + h] = 0.0
    _recompute_cross_horizon_features(cand_out, ctx_out)
    return cand_out, ctx_out


def _coerce_cand_feats(raw: Any, max_cands: int) -> tuple[np.ndarray, int]:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] != CAND_FEAT_DIM:
            raise ValueError(f"cand_feats inner dim {arr.shape[1]} != {CAND_FEAT_DIM}")
        k = min(arr.shape[0], max_cands)
        out = np.zeros((max_cands, CAND_FEAT_DIM), dtype=np.float32)
        out[:k] = arr[:k]
        return out, k
    if arr.ndim == 1:
        if arr.size % CAND_FEAT_DIM != 0:
            raise ValueError(
                f"flat cand_feats length {arr.size} is not divisible by {CAND_FEAT_DIM}"
            )
        k_raw = arr.size // CAND_FEAT_DIM
        k = min(k_raw, max_cands)
        out = np.zeros((max_cands, CAND_FEAT_DIM), dtype=np.float32)
        out[:k] = arr[: k * CAND_FEAT_DIM].reshape(k, CAND_FEAT_DIM)
        return out, k
    raise ValueError(f"unexpected cand_feats ndim={arr.ndim}")


def _outcome_to_wdl_idx(raw: Any) -> int:
    if raw is None:
        return -1
    val = int(raw)
    if val == 1:
        return 0
    if val == 0:
        return 1
    if val == -1:
        return 2
    raise ValueError(f"unsupported mover_outcome {val!r}; expected -1, 0, or 1")


class Sys2Dataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory tensor dataset loaded from one or more Sys2 Parquet shards."""

    def __init__(
        self,
        *,
        game_ids: list[str],
        cand_feats: np.ndarray,
        cand_mask: np.ndarray,
        prior_probs: np.ndarray,
        ctx_feats: np.ndarray,
        style_vec: np.ndarray,
        prior_wdl: np.ndarray,
        target_idx: np.ndarray,
        wdl_target: np.ndarray,
        pred_think_s: np.ndarray,
        target_think_s: np.ndarray,
        self_clock_s: np.ndarray,
        tc_inc: np.ndarray,
        has_think: np.ndarray,
    ) -> None:
        self.game_ids = game_ids
        self.cand_feats = torch.from_numpy(cand_feats)
        self.cand_mask = torch.from_numpy(cand_mask)
        self.prior_probs = torch.from_numpy(prior_probs)
        self.ctx_feats = torch.from_numpy(ctx_feats)
        self.style_vec = torch.from_numpy(style_vec)
        self.prior_wdl = torch.from_numpy(prior_wdl)
        self.target_idx = torch.from_numpy(target_idx)
        self.wdl_target = torch.from_numpy(wdl_target)
        self.pred_think_s = torch.from_numpy(pred_think_s)
        self.target_think_s = torch.from_numpy(target_think_s)
        self.self_clock_s = torch.from_numpy(self_clock_s)
        self.tc_inc = torch.from_numpy(tc_inc)
        self.has_think = torch.from_numpy(has_think)

    def __len__(self) -> int:
        return len(self.game_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "cand_feats": self.cand_feats[idx],
            "cand_mask": self.cand_mask[idx],
            "prior_probs": self.prior_probs[idx],
            "ctx_feats": self.ctx_feats[idx],
            "style_vec": self.style_vec[idx],
            "prior_wdl": self.prior_wdl[idx],
            "target_idx": self.target_idx[idx],
            "wdl_target": self.wdl_target[idx],
            "pred_think_s": self.pred_think_s[idx],
            "target_think_s": self.target_think_s[idx],
            "self_clock_s": self.self_clock_s[idx],
            "tc_inc": self.tc_inc[idx],
            "has_think": self.has_think[idx],
        }


def resolve_shard_paths(inputs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.parquet")))
        elif p.exists():
            paths.append(p)
        else:
            matches = sorted(Path().glob(str(item)))
            if not matches:
                raise FileNotFoundError(f"shard path not found: {item}")
            paths.extend(matches)
    if not paths:
        raise FileNotFoundError("no Parquet shard files found")
    return paths


def load_sys2_shards(
    shard_paths: Sequence[str | Path],
    *,
    max_candidates: int = MAX_CANDIDATES,
) -> Sys2Dataset:
    files = resolve_shard_paths(shard_paths)
    rows: list[dict[str, Any]] = []
    for path in files:
        table = pq.read_table(path)
        rows.extend(table.to_pylist())

    if not rows:
        raise ValueError("loaded zero rows from Sys2 Parquet shards")

    game_ids: list[str] = []
    cand_feats_list: list[np.ndarray] = []
    cand_mask_list: list[np.ndarray] = []
    prior_probs_list: list[np.ndarray] = []
    ctx_feats_list: list[np.ndarray] = []
    style_vec_list: list[np.ndarray] = []
    prior_wdl_list: list[np.ndarray] = []
    target_idx_list: list[int] = []
    wdl_target_list: list[int] = []
    pred_think_list: list[float] = []
    target_think_list: list[float] = []
    self_clock_list: list[float] = []
    tc_inc_list: list[float] = []
    has_think_list: list[bool] = []

    for row in rows:
        target = int(row["target_idx"])
        if target < 0 or target >= max_candidates:
            continue

        cf, k_cf = _coerce_cand_feats(row["cand_feats"], max_candidates)
        raw_prior = np.asarray(row["prior_probs"], dtype=np.float32)
        k_p = min(raw_prior.size, max_candidates)
        pp = np.zeros(max_candidates, dtype=np.float32)
        pp[:k_p] = np.maximum(raw_prior[:k_p], 0.0)

        mask = np.zeros(max_candidates, dtype=bool)
        raw_mask = row.get("cand_mask")
        if raw_mask is not None:
            m_arr = np.asarray(raw_mask, dtype=bool)
            k_m = min(m_arr.size, max_candidates)
            mask[:k_m] = m_arr[:k_m]
        else:
            n_valid = int(row.get("n_candidates", min(k_cf, k_p)))
            mask[: min(n_valid, max_candidates)] = True

        if not bool(mask[target]):
            continue

        valid_prior_sum = float(pp[mask].sum())
        if valid_prior_sum <= 0.0:
            pp[mask] = 1.0 / float(mask.sum())
        else:
            pp[mask] /= valid_prior_sum
        pp[~mask] = 0.0

        ctx = np.asarray(row["ctx_feats"], dtype=np.float32)
        if ctx.shape != (CTX_FEAT_DIM,):
            raise ValueError(f"expected ctx_feats shape ({CTX_FEAT_DIM},), got {ctx.shape}")

        raw_style = row.get("style_vec")
        if raw_style is None:
            style = np.zeros(STYLE_DIM, dtype=np.float32)
        else:
            style = np.asarray(raw_style, dtype=np.float32)
            if style.shape != (STYLE_DIM,):
                raise ValueError(f"expected style_vec shape ({STYLE_DIM},), got {style.shape}")

        raw_wdl = row.get("prior_wdl")
        if raw_wdl is None:
            raw_wdl = row.get("pred_wdl")
        if raw_wdl is None:
            pwdl = np.full(3, 1.0 / 3.0, dtype=np.float32)
        else:
            pwdl = np.asarray(raw_wdl, dtype=np.float32)
            if pwdl.shape != (3,):
                raise ValueError(f"expected prior_wdl/pred_wdl shape (3,), got {pwdl.shape}")
            w_sum = float(pwdl.sum())
            pwdl = np.maximum(pwdl, 0.0) / w_sum if w_sum > 0.0 else np.full(3, 1.0 / 3.0, dtype=np.float32)

        if row.get("wdl_target") is not None:
            wt = int(row["wdl_target"])
            if wt not in (-1, 0, 1, 2):
                raise ValueError(f"invalid wdl_target {wt!r}")
        else:
            raw_outcome = row.get("target_wdl_outcome")
            if raw_outcome is None:
                raw_outcome = row.get("mover_outcome")
            wt = _outcome_to_wdl_idx(raw_outcome)

        raw_pred_t = row.get("pred_think_s")
        if raw_pred_t is None:
            raw_pred_t = row.get("prior_think_s")
        raw_tgt_t = row.get("target_think_s")
        raw_clk = row.get("self_clock_before")
        if raw_clk is None:
            raw_clk = row.get("self_clock_s")
        if raw_clk is None and row.get("tc_base") is not None:
            # annotate_sys2.py stores normalized remaining clock fraction in ctx_feats[5].
            raw_clk = float(ctx[5]) * max(float(row["tc_base"]), 1.0)
        raw_inc = row.get("tc_inc", 0.0)

        valid_think = (
            raw_pred_t is not None
            and raw_tgt_t is not None
            and raw_clk is not None
            and math.isfinite(float(raw_pred_t))
            and math.isfinite(float(raw_tgt_t))
            and math.isfinite(float(raw_clk))
            and float(raw_pred_t) >= 0.0
            and float(raw_tgt_t) >= 0.0
            and float(raw_clk) >= 0.0
        )

        game_ids.append(str(row["game_id"]))
        cand_feats_list.append(cf)
        cand_mask_list.append(mask)
        prior_probs_list.append(pp)
        ctx_feats_list.append(ctx)
        style_vec_list.append(style)
        prior_wdl_list.append(pwdl)
        target_idx_list.append(target)
        wdl_target_list.append(wt)
        pred_think_list.append(float(raw_pred_t) if valid_think else 0.0)
        target_think_list.append(float(raw_tgt_t) if valid_think else 0.0)
        self_clock_list.append(float(raw_clk) if valid_think else 0.0)
        tc_inc_list.append(0.0 if raw_inc is None else float(raw_inc))
        has_think_list.append(valid_think)

    if not game_ids:
        raise ValueError("no valid training rows remained after filtering target_idx/cand_mask")

    return Sys2Dataset(
        game_ids=game_ids,
        cand_feats=np.stack(cand_feats_list, axis=0),
        cand_mask=np.stack(cand_mask_list, axis=0),
        prior_probs=np.stack(prior_probs_list, axis=0),
        ctx_feats=np.stack(ctx_feats_list, axis=0),
        style_vec=np.stack(style_vec_list, axis=0),
        prior_wdl=np.stack(prior_wdl_list, axis=0),
        target_idx=np.asarray(target_idx_list, dtype=np.int64),
        wdl_target=np.asarray(wdl_target_list, dtype=np.int64),
        pred_think_s=np.asarray(pred_think_list, dtype=np.float32),
        target_think_s=np.asarray(target_think_list, dtype=np.float32),
        self_clock_s=np.asarray(self_clock_list, dtype=np.float32),
        tc_inc=np.asarray(tc_inc_list, dtype=np.float32),
        has_think=np.asarray(has_think_list, dtype=bool),
    )


def split_by_game_id(
    game_ids: Sequence[str],
    *,
    val_frac: float = 0.10,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Split row indices into train/val with zero game_id overlap."""
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must lie in (0, 1), got {val_frac}")
    unique_games = sorted(set(game_ids))
    if len(unique_games) < 2:
        raise ValueError(
            f"need at least 2 distinct game_ids for train/val split, got {len(unique_games)}"
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_games))
    n_val_games = max(1, min(len(unique_games) - 1, int(round(len(unique_games) * val_frac))))
    val_games = {unique_games[int(i)] for i in perm[:n_val_games]}

    train_idx: list[int] = []
    val_idx: list[int] = []
    for idx, gid in enumerate(game_ids):
        if gid in val_games:
            val_idx.append(idx)
        else:
            train_idx.append(idx)
    return train_idx, val_idx


def compute_sys2_loss(
    model: PonderSys2Reranker,
    batch: dict[str, torch.Tensor],
    cfg: TrainSys2Config,
    *,
    apply_dropout: bool,
    dropout_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    cand_feats = batch["cand_feats"]
    ctx_feats = batch["ctx_feats"]
    if apply_dropout and cfg.horizon_drop_prob > 0.0:
        cand_feats, ctx_feats = apply_horizon_dropout(
            cand_feats, ctx_feats, cfg.horizon_drop_prob, generator=dropout_gen
        )

    out = model(
        cand_feats=cand_feats,
        cand_mask=batch["cand_mask"],
        prior_probs=batch["prior_probs"],
        ctx_feats=ctx_feats,
        style_vec=batch["style_vec"],
        prior_wdl=batch["prior_wdl"],
    )

    target_idx = batch["target_idx"]
    move_loss = F.cross_entropy(out.logits, target_idx)

    mask_f = batch["cand_mask"].to(dtype=out.delta_logits.dtype)
    delta_l2 = (out.delta_logits.pow(2) * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    total_loss = move_loss + cfg.delta_l2_weight * delta_l2

    wdl_loss_val = 0.0
    wdl_target = batch["wdl_target"]
    valid_wdl = wdl_target >= 0
    if cfg.wdl_loss_weight > 0.0 and bool(valid_wdl.any()):
        wdl_loss = F.cross_entropy(out.wdl_logits[valid_wdl], wdl_target[valid_wdl])
        total_loss = total_loss + cfg.wdl_loss_weight * wdl_loss
        wdl_loss_val = float(wdl_loss.detach())

    think_loss_val = 0.0
    has_think = batch["has_think"]
    if cfg.think_loss_weight > 0.0 and bool(has_think.any()):
        pred_t = bounded_think_time(
            batch["pred_think_s"][has_think],
            out.log_scale[has_think],
            out.budget_frac_logit[has_think],
            batch["self_clock_s"][has_think],
            batch["tc_inc"][has_think],
        )
        think_loss = F.huber_loss(
            pred_t,
            batch["target_think_s"][has_think],
            delta=cfg.think_huber_delta,
        )
        total_loss = total_loss + cfg.think_loss_weight * think_loss
        think_loss_val = float(think_loss.detach())

    preds = out.logits.argmax(dim=-1)
    top1 = float((preds == target_idx).to(dtype=torch.float32).mean().detach())

    stats = {
        "loss": float(total_loss.detach()),
        "move_nll": float(move_loss.detach()),
        "wdl_loss": wdl_loss_val,
        "think_loss": think_loss_val,
        "delta_l2": float(delta_l2.detach()),
        "top1": top1,
        "n": float(target_idx.shape[0]),
    }
    return total_loss, stats


def _build_optimizer(model: nn.Module, *, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _cosine_lr(
    step: int,
    total_steps: int,
    *,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device=device, non_blocking=True) for k, v in batch.items()}


def _aggregate_epoch_stats(records: list[dict[str, float]]) -> dict[str, float]:
    total_n = sum(r["n"] for r in records)
    if total_n <= 0.0:
        return {"loss": 0.0, "move_nll": 0.0, "wdl_loss": 0.0, "think_loss": 0.0, "delta_l2": 0.0, "top1": 0.0}
    keys = ("loss", "move_nll", "wdl_loss", "think_loss", "delta_l2", "top1")
    return {k: sum(r[k] * r["n"] for r in records) / total_n for k in keys}


def train_sys2(
    dataset: Sys2Dataset,
    out_dir: str | Path,
    *,
    model_cfg: Sys2RerankerConfig | None = None,
    train_cfg: TrainSys2Config | None = None,
) -> dict[str, Any]:
    m_cfg = model_cfg or Sys2RerankerConfig()
    t_cfg = train_cfg or TrainSys2Config()

    torch.manual_seed(t_cfg.seed)
    np.random.seed(t_cfg.seed)
    device = _resolve_device(t_cfg.device)

    train_idx, val_idx = split_by_game_id(
        dataset.game_ids,
        val_frac=t_cfg.val_frac,
        seed=t_cfg.seed,
    )
    train_games = {dataset.game_ids[i] for i in train_idx}
    val_games = {dataset.game_ids[i] for i in val_idx}
    if train_games & val_games:
        raise RuntimeError("game_id leakage detected between train and validation splits")

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=t_cfg.batch_size,
        shuffle=True,
        num_workers=t_cfg.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=t_cfg.batch_size,
        shuffle=False,
        num_workers=t_cfg.num_workers,
        drop_last=False,
    )

    model = PonderSys2Reranker(m_cfg).to(device)
    optimizer = _build_optimizer(model, lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)

    total_steps = max(1, t_cfg.epochs * len(train_loader))
    warmup_steps = int(round(total_steps * t_cfg.warmup_frac))
    dropout_gen = torch.Generator(device=device)
    dropout_gen.manual_seed(t_cfg.seed + 1009)

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = dest_dir / "best_sys2.pt"
    metrics_path = dest_dir / "metrics.json"

    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    global_step = 0
    start_time = time.monotonic()

    for epoch in range(1, t_cfg.epochs + 1):
        model.train()
        train_batches: list[dict[str, float]] = []
        for raw_batch in train_loader:
            lr_now = _cosine_lr(
                global_step,
                total_steps,
                base_lr=t_cfg.lr,
                min_lr=t_cfg.min_lr,
                warmup_steps=warmup_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, stats = compute_sys2_loss(
                model,
                batch,
                t_cfg,
                apply_dropout=True,
                dropout_gen=dropout_gen,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.grad_clip)
            optimizer.step()
            train_batches.append(stats)
            global_step += 1

        model.eval()
        val_batches: list[dict[str, float]] = []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = _move_batch(raw_batch, device)
                _, stats = compute_sys2_loss(model, batch, t_cfg, apply_dropout=False)
                val_batches.append(stats)

        train_summary = _aggregate_epoch_stats(train_batches)
        val_summary = _aggregate_epoch_stats(val_batches)
        epoch_row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": train_summary,
            "val": val_summary,
        }
        history.append(epoch_row)

        if val_summary["loss"] < best_val_loss:
            best_val_loss = val_summary["loss"]
            best_epoch = epoch
            model.save_checkpoint(
                best_ckpt,
                metadata={
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_move_nll": val_summary["move_nll"],
                    "val_top1": val_summary["top1"],
                    "train_cfg": asdict(t_cfg),
                },
            )

    elapsed_s = time.monotonic() - start_time
    report = {
        "model_config": m_cfg.to_dict(),
        "train_config": asdict(t_cfg),
        "n_parameters": model.count_parameters(),
        "n_train_rows": len(train_idx),
        "n_val_rows": len(val_idx),
        "n_train_games": len(train_games),
        "n_val_games": len(val_games),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_ckpt),
        "elapsed_s": elapsed_s,
        "history": history,
    }
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PonderSys2Reranker on Sys2 Parquet shards.")
    parser.add_argument("--shards", nargs="+", required=True, help="Parquet shard files or directories.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and metrics.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--horizon-drop-prob", type=float, default=0.25)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--wdl-weight", type=float, default=0.25)
    parser.add_argument("--think-weight", type=float, default=0.10)
    parser.add_argument("--think-huber-delta", type=float, default=2.0)
    parser.add_argument("--delta-l2-weight", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    dataset = load_sys2_shards(args.shards)
    model_cfg = Sys2RerankerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    train_cfg = TrainSys2Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        warmup_frac=args.warmup_frac,
        grad_clip=args.grad_clip,
        horizon_drop_prob=args.horizon_drop_prob,
        val_frac=args.val_frac,
        wdl_loss_weight=args.wdl_weight,
        think_loss_weight=args.think_weight,
        think_huber_delta=args.think_huber_delta,
        delta_l2_weight=args.delta_l2_weight,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
    )
    report = train_sys2(dataset, args.out_dir, model_cfg=model_cfg, train_cfg=train_cfg)
    print(
        f"trained {report['n_parameters']} params on {report['n_train_rows']} rows "
        f"({report['n_train_games']} train / {report['n_val_games']} val games); "
        f"best_epoch={report['best_epoch']} best_val_loss={report['best_val_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
