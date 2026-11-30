from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_CANDIDATES = 16
CAND_FEAT_DIM = 36
CTX_FEAT_DIM = 32
STYLE_DIM = 32
HPD_FEAT_DIM = 10

# Horizon feature layout shared with features.py and train_sys2.py:
# cand_feats[:, :, 0:16] are static/prior features; 16:32 hold 4 horizons x 4 dims;
# 32:35 hold consecutive wp deltas and 35 holds best-move flip fraction.
# ctx_feats[:, 0:28] are static/clock/context features; 28:32 hold 4 horizon flags.
CAND_STATIC_DIM = 16
CAND_HORIZON_DIM = 4
CAND_CROSS_HORIZON_OFFSET = 32
NUM_HORIZONS = 4
CTX_HORIZON_OFFSET = 28

_MASKED_LOGIT = -1e9
_LOG_SCALE_CLIP = 3.0
_NO_INC_MAX_FRAC = 0.35
_NO_INC_MIN_FRAC = 0.05
_FLAG_CRITICAL_CLOCK_S = 3.0
_FLAG_RAMP_END_CLOCK_S = 15.0
_FLAG_CRITICAL_CAP_S = 0.1


@dataclass(slots=True, frozen=True)
class Sys2RerankerConfig:
    cand_feat_dim: int = CAND_FEAT_DIM
    ctx_feat_dim: int = CTX_FEAT_DIM
    style_dim: int = STYLE_DIM
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 768
    dropout: float = 0.1
    max_candidates: int = MAX_CANDIDATES

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {self.dropout}")

    def to_dict(self) -> dict[str, int | float]:
        return {
            "cand_feat_dim": self.cand_feat_dim,
            "ctx_feat_dim": self.ctx_feat_dim,
            "style_dim": self.style_dim,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
            "max_candidates": self.max_candidates,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sys2RerankerConfig:
        return cls(
            cand_feat_dim=int(data.get("cand_feat_dim", CAND_FEAT_DIM)),
            ctx_feat_dim=int(data.get("ctx_feat_dim", CTX_FEAT_DIM)),
            style_dim=int(data.get("style_dim", STYLE_DIM)),
            d_model=int(data.get("d_model", 192)),
            n_heads=int(data.get("n_heads", 6)),
            n_layers=int(data.get("n_layers", 4)),
            d_ff=int(data.get("d_ff", 768)),
            dropout=float(data.get("dropout", 0.1)),
            max_candidates=int(data.get("max_candidates", MAX_CANDIDATES)),
        )


@dataclass(slots=True)
class Sys2Output:
    logits: torch.Tensor
    probs: torch.Tensor
    delta_logits: torch.Tensor
    wdl_logits: torch.Tensor
    wdl_probs: torch.Tensor
    wdl_delta: torch.Tensor
    log_scale: torch.Tensor
    budget_frac_logit: torch.Tensor


@overload
def bounded_think_time(
    pred_think_s: float,
    log_scale: float,
    budget_frac_logit: float,
    self_clock_s: float,
    tc_inc: float,
) -> float: ...


@overload
def bounded_think_time(
    pred_think_s: torch.Tensor,
    log_scale: torch.Tensor,
    budget_frac_logit: torch.Tensor,
    self_clock_s: torch.Tensor,
    tc_inc: torch.Tensor,
) -> torch.Tensor: ...


def bounded_think_time(
    pred_think_s: float | torch.Tensor,
    log_scale: float | torch.Tensor,
    budget_frac_logit: float | torch.Tensor,
    self_clock_s: float | torch.Tensor,
    tc_inc: float | torch.Tensor,
) -> float | torch.Tensor:
    """Scale predicted think time and enforce clock survival ceilings.

    In no-increment games (tc_inc <= 0), never burns more than 0.35 * self_clock_s
    and caps near 0.1s once the clock enters critical flag pressure (<= 3.0s).
    """
    is_tensor = any(
        isinstance(x, torch.Tensor)
        for x in (pred_think_s, log_scale, budget_frac_logit, self_clock_s, tc_inc)
    )
    if not is_tensor:
        pred = max(0.0, float(pred_think_s))
        scale = math.exp(max(-_LOG_SCALE_CLIP, min(_LOG_SCALE_CLIP, float(log_scale))))
        raw = pred * scale
        clock = max(0.0, float(self_clock_s))
        inc = max(0.0, float(tc_inc))
        sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(budget_frac_logit)))))

        if inc <= 0.0:
            hard_cap = _NO_INC_MAX_FRAC * clock
            learned_cap = (_NO_INC_MIN_FRAC + (_NO_INC_MAX_FRAC - _NO_INC_MIN_FRAC) * sig) * clock
            if clock <= _FLAG_CRITICAL_CLOCK_S:
                flag_cap = min(_FLAG_CRITICAL_CAP_S, hard_cap)
            elif clock < _FLAG_RAMP_END_CLOCK_S:
                t = (clock - _FLAG_CRITICAL_CLOCK_S) / (
                    _FLAG_RAMP_END_CLOCK_S - _FLAG_CRITICAL_CLOCK_S
                )
                end_cap = _NO_INC_MAX_FRAC * _FLAG_RAMP_END_CLOCK_S
                flag_cap = _FLAG_CRITICAL_CAP_S + (end_cap - _FLAG_CRITICAL_CAP_S) * (t * t)
                flag_cap = min(flag_cap, hard_cap)
            else:
                flag_cap = hard_cap
            cap = min(learned_cap, flag_cap, hard_cap)
        else:
            learned_cap = (0.05 + 0.45 * sig) * clock + 0.9 * inc
            hard_cap = max(0.0, clock + 0.9 * inc - 0.1)
            cap = min(learned_cap, hard_cap)

        return max(0.0, min(raw, cap))

    ref = next(
        x
        for x in (pred_think_s, log_scale, budget_frac_logit, self_clock_s, tc_inc)
        if isinstance(x, torch.Tensor)
    )
    dtype = ref.dtype if ref.is_floating_point() else torch.float32
    device = ref.device

    def _to_tensor(val: float | torch.Tensor) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val.to(device=device, dtype=dtype)
        return torch.as_tensor(val, device=device, dtype=dtype)

    pred_t = _to_tensor(pred_think_s).clamp(min=0.0)
    scale_t = torch.exp(_to_tensor(log_scale).clamp(-_LOG_SCALE_CLIP, _LOG_SCALE_CLIP))
    raw_t = pred_t * scale_t
    clock_t = _to_tensor(self_clock_s).clamp(min=0.0)
    inc_t = _to_tensor(tc_inc).clamp(min=0.0)
    sig_t = torch.sigmoid(_to_tensor(budget_frac_logit))

    no_inc_hard = _NO_INC_MAX_FRAC * clock_t
    no_inc_learned = (
        _NO_INC_MIN_FRAC + (_NO_INC_MAX_FRAC - _NO_INC_MIN_FRAC) * sig_t
    ) * clock_t

    t_ramp = (
        (clock_t - _FLAG_CRITICAL_CLOCK_S)
        / (_FLAG_RAMP_END_CLOCK_S - _FLAG_CRITICAL_CLOCK_S)
    ).clamp(0.0, 1.0)
    end_cap = _NO_INC_MAX_FRAC * _FLAG_RAMP_END_CLOCK_S
    ramp_cap = _FLAG_CRITICAL_CAP_S + (end_cap - _FLAG_CRITICAL_CAP_S) * (t_ramp * t_ramp)
    flag_cap = torch.where(
        clock_t >= _FLAG_RAMP_END_CLOCK_S,
        no_inc_hard,
        torch.minimum(ramp_cap, no_inc_hard),
    )
    no_inc_cap = torch.minimum(torch.minimum(no_inc_learned, flag_cap), no_inc_hard)

    inc_learned = (0.05 + 0.45 * sig_t) * clock_t + 0.9 * inc_t
    inc_hard = (clock_t + 0.9 * inc_t - 0.1).clamp(min=0.0)
    inc_cap = torch.minimum(inc_learned, inc_hard)

    cap_t = torch.where(inc_t <= 0.0, no_inc_cap, inc_cap)
    return torch.minimum(raw_t, cap_t).clamp(min=0.0)


class _OnnxExportWrapper(nn.Module):
    def __init__(self, model: PonderSys2Reranker) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        prior_probs: torch.Tensor,
        ctx_feats: torch.Tensor,
        style_vec: torch.Tensor,
        prior_wdl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(
            cand_feats=cand_feats,
            cand_mask=cand_mask,
            prior_probs=prior_probs,
            ctx_feats=ctx_feats,
            style_vec=style_vec,
            prior_wdl=prior_wdl,
        )
        return (
            out.logits,
            out.probs,
            out.wdl_logits,
            out.wdl_probs,
            out.log_scale,
            out.budget_frac_logit,
        )


class PonderSys2Reranker(nn.Module):
    """Permutation-invariant set-transformer reranker over bounded-horizon candidates."""

    def __init__(self, config: Sys2RerankerConfig | None = None) -> None:
        super().__init__()
        cfg = config or Sys2RerankerConfig()
        self.config = cfg
        self.metadata: dict[str, Any] = {}

        ctx_in_dim = cfg.ctx_feat_dim + cfg.style_dim
        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )

        self.cand_proj = nn.Linear(cfg.cand_feat_dim, cfg.d_model)
        self.film_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.cand_norm = nn.LayerNorm(cfg.d_model)
        self.cand_act = nn.GELU()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.cls_ctx_proj = nn.Linear(cfg.d_model, cfg.d_model)

        # Pre-LN encoder without positional embeddings keeps the candidate set strictly unordered.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        self.delta_logit_head = nn.Linear(cfg.d_model, 1)
        self.wdl_delta_head = nn.Linear(cfg.d_model, 3)
        self.think_scale_head = nn.Linear(cfg.d_model, 2)

        self._init_residual_heads()

    def _init_residual_heads(self) -> None:
        # Exact zero init preserves the base prior distribution, WDL, and think scale at step 0.
        for head in (self.delta_logit_head, self.wdl_delta_head, self.think_scale_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        prior_probs: torch.Tensor,
        ctx_feats: torch.Tensor,
        style_vec: torch.Tensor | None = None,
        prior_wdl: torch.Tensor | None = None,
    ) -> Sys2Output:
        batch_size, n_cands, feat_dim = cand_feats.shape
        if feat_dim != self.config.cand_feat_dim:
            raise ValueError(
                f"expected cand_feats last dim {self.config.cand_feat_dim}, got {feat_dim}"
            )
        if ctx_feats.shape != (batch_size, self.config.ctx_feat_dim):
            raise ValueError(
                f"expected ctx_feats shape ({batch_size}, {self.config.ctx_feat_dim}), "
                f"got {tuple(ctx_feats.shape)}"
            )
        if cand_mask.shape != (batch_size, n_cands):
            raise ValueError(
                f"expected cand_mask shape ({batch_size}, {n_cands}), got {tuple(cand_mask.shape)}"
            )
        if prior_probs.shape != (batch_size, n_cands):
            raise ValueError(
                f"expected prior_probs shape ({batch_size}, {n_cands}), "
                f"got {tuple(prior_probs.shape)}"
            )

        if style_vec is None:
            style = torch.zeros(
                (batch_size, self.config.style_dim),
                dtype=ctx_feats.dtype,
                device=ctx_feats.device,
            )
        else:
            if style_vec.shape != (batch_size, self.config.style_dim):
                raise ValueError(
                    f"expected style_vec shape ({batch_size}, {self.config.style_dim}), "
                    f"got {tuple(style_vec.shape)}"
                )
            style = style_vec.to(dtype=ctx_feats.dtype, device=ctx_feats.device)

        valid_mask = cand_mask.bool()
        ctx_emb = self.ctx_encoder(torch.cat([ctx_feats, style], dim=-1))

        gamma, beta = self.film_proj(ctx_emb).chunk(2, dim=-1)
        cand_h = self.cand_proj(cand_feats)
        cand_h = (1.0 + gamma.unsqueeze(1)) * cand_h + beta.unsqueeze(1)
        cand_h = self.cand_act(self.cand_norm(cand_h))

        cls_tok = self.cls_token.expand(batch_size, -1, -1) + self.cls_ctx_proj(ctx_emb).unsqueeze(1)
        seq = torch.cat([cls_tok, cand_h], dim=1)

        cls_not_padded = torch.zeros((batch_size, 1), dtype=torch.bool, device=cand_feats.device)
        key_padding_mask = torch.cat([cls_not_padded, ~valid_mask], dim=1)
        encoded = self.final_norm(self.encoder(seq, src_key_padding_mask=key_padding_mask))

        cls_out = encoded[:, 0, :]
        cand_out = encoded[:, 1:, :]

        raw_delta = self.delta_logit_head(cand_out).squeeze(-1)
        delta_logits = torch.where(valid_mask, raw_delta, torch.zeros_like(raw_delta))

        log_prior = torch.log(prior_probs.clamp(min=1e-12))
        masked_fill = torch.full_like(delta_logits, _MASKED_LOGIT)
        logits = torch.where(valid_mask, log_prior + delta_logits, masked_fill)
        probs = F.softmax(logits, dim=-1)
        probs = torch.where(valid_mask, probs, torch.zeros_like(probs))

        wdl_delta = self.wdl_delta_head(cls_out)
        if prior_wdl is None:
            base_wdl_logits = torch.zeros(
                (batch_size, 3), dtype=wdl_delta.dtype, device=wdl_delta.device
            )
        else:
            if prior_wdl.shape != (batch_size, 3):
                raise ValueError(
                    f"expected prior_wdl shape ({batch_size}, 3), got {tuple(prior_wdl.shape)}"
                )
            base_wdl_logits = torch.log(
                prior_wdl.to(dtype=wdl_delta.dtype, device=wdl_delta.device).clamp(min=0.0) + 1e-6
            )
        wdl_logits = base_wdl_logits + wdl_delta
        wdl_probs = F.softmax(wdl_logits, dim=-1)

        think_raw = self.think_scale_head(cls_out)
        log_scale = think_raw[:, 0]
        budget_frac_logit = think_raw[:, 1]

        return Sys2Output(
            logits=logits,
            probs=probs,
            delta_logits=delta_logits,
            wdl_logits=wdl_logits,
            wdl_probs=wdl_probs,
            wdl_delta=wdl_delta,
            log_scale=log_scale,
            budget_frac_logit=budget_frac_logit,
        )

    def count_parameters(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
            "metadata": dict(metadata) if metadata is not None else dict(self.metadata),
        }
        torch.save(payload, dest)
        return dest

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> PonderSys2Reranker:
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        cfg = Sys2RerankerConfig.from_dict(payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"])
        model.metadata = dict(payload.get("metadata", {}))
        return model

    def export_onnx(
        self,
        path: str | Path,
        *,
        opset_version: int = 17,
        num_candidates: int | None = None,
    ) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        k = self.config.max_candidates if num_candidates is None else int(num_candidates)

        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        wrapper = _OnnxExportWrapper(self).eval()

        cand_feats = torch.zeros((1, k, self.config.cand_feat_dim), device=device)
        cand_mask = torch.ones((1, k), dtype=torch.bool, device=device)
        prior_probs = torch.full((1, k), 1.0 / k, device=device)
        ctx_feats = torch.zeros((1, self.config.ctx_feat_dim), device=device)
        style_vec = torch.zeros((1, self.config.style_dim), device=device)
        prior_wdl = torch.full((1, 3), 1.0 / 3.0, device=device)

        try:
            torch.onnx.export(
                wrapper,
                (cand_feats, cand_mask, prior_probs, ctx_feats, style_vec, prior_wdl),
                str(dest),
                input_names=[
                    "cand_feats",
                    "cand_mask",
                    "prior_probs",
                    "ctx_feats",
                    "style_vec",
                    "prior_wdl",
                ],
                output_names=[
                    "logits",
                    "probs",
                    "wdl_logits",
                    "wdl_probs",
                    "log_scale",
                    "budget_frac_logit",
                ],
                dynamic_axes={
                    "cand_feats": {0: "batch", 1: "candidates"},
                    "cand_mask": {0: "batch", 1: "candidates"},
                    "prior_probs": {0: "batch", 1: "candidates"},
                    "ctx_feats": {0: "batch"},
                    "style_vec": {0: "batch"},
                    "prior_wdl": {0: "batch"},
                    "logits": {0: "batch", 1: "candidates"},
                    "probs": {0: "batch", 1: "candidates"},
                    "wdl_logits": {0: "batch"},
                    "wdl_probs": {0: "batch"},
                    "log_scale": {0: "batch"},
                    "budget_frac_logit": {0: "batch"},
                },
                opset_version=opset_version,
                dynamo=False,
            )
        finally:
            if was_training:
                self.train()
        return dest
