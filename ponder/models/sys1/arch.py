from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ponder.models.sys1.encoding import (
    HISTORY_FEAT_DIM,
    HISTORY_LEN,
    MOVE_FROM_SQUARES,
    MOVE_PROMO_TYPES,
    MOVE_TO_SQUARES,
    SQUARE_FEAT_DIM,
    TEMPORAL_FEAT_DIM,
    THINK_BINS,
    VOCAB_SIZE,
)
from ponder.train.fp8 import can_use_fp8_linear, fp8_linear

ArmName = Literal["fixed_gab", "history_gab", "looped_gab"]
NUM_TEMPORAL_TOKENS = 4
NUM_BOARD_SQUARES = 64
SEQ_LEN = NUM_TEMPORAL_TOKENS + NUM_BOARD_SQUARES  # 68


@dataclass
class Sys1Config:
    arm: ArmName = "fixed_gab"
    d_model: int = 448
    n_heads: int = 8
    n_layers: int = 8
    n_loops: int = 1
    d_ff: int = 1536
    dropout: float = 0.05
    vocab_size: int = VOCAB_SIZE
    think_bins: int = THINK_BINS
    square_feat_dim: int = SQUARE_FEAT_DIM
    temporal_feat_dim: int = TEMPORAL_FEAT_DIM
    history_len: int = HISTORY_LEN
    history_feat_dim: int = HISTORY_FEAT_DIM
    policy_head_dim: int = 128

    def __post_init__(self) -> None:
        if self.arm not in ("fixed_gab", "history_gab", "looped_gab"):
            raise ValueError(f"unsupported Sys1 arm: {self.arm!r}")
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers <= 0 or self.n_loops <= 0:
            raise ValueError("n_layers and n_loops must be positive")
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"vocab_size must equal {VOCAB_SIZE}, got {self.vocab_size}")
        if self.think_bins <= 0:
            raise ValueError("think_bins must be positive")

    @property
    def uses_history(self) -> bool:
        return self.arm in ("history_gab", "looped_gab")

    @property
    def effective_layers(self) -> int:
        return self.n_layers * self.n_loops

    @classmethod
    def for_arm(cls, arm: ArmName, **overrides: Any) -> Sys1Config:
        """Return parameter-matched (~23.8M-24.4M) default config for an ablation arm."""
        presets: dict[str, dict[str, Any]] = {
            "fixed_gab": {
                "arm": "fixed_gab",
                "d_model": 448,
                "n_heads": 8,
                "n_layers": 8,
                "n_loops": 1,
                "d_ff": 1536,
            },
            "history_gab": {
                "arm": "history_gab",
                "d_model": 416,
                "n_heads": 8,
                "n_layers": 8,
                "n_loops": 1,
                "d_ff": 1152,
            },
            "looped_gab": {
                "arm": "looped_gab",
                "d_model": 576,
                "n_heads": 8,
                "n_layers": 4,
                "n_loops": 3,
                "d_ff": 1664,
            },
        }
        if arm not in presets:
            raise ValueError(f"unsupported Sys1 arm: {arm!r}")
        params = dict(presets[arm])
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sys1Config:
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class Sys1Output:
    # Unnormalized policy logits over the 1858 canonical white-POV moves [B, VOCAB_SIZE].
    policy_logits: torch.Tensor
    # Side-to-move [win, draw, loss] logits [B, 3].
    wdl_logits: torch.Tensor
    # Binary resignation logit [B].
    resign_logit: torch.Tensor
    # Log-spaced think-time bin logits [B, THINK_BINS].
    think_logits: torch.Tensor


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm") and not torch.onnx.is_in_onnx_export():
            if x.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def _linear_op(x: torch.Tensor, weight: torch.Tensor, use_fp8: bool) -> torch.Tensor:
    if use_fp8 and can_use_fp8_linear(x, weight):
        return fp8_linear(x, weight)
    return F.linear(x, weight.to(x.dtype))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.use_fp8_linear = False

    def fused_gate_up_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.use_fp8_linear:
            return torch.cat((self.w_gate.weight, self.w_up.weight), dim=0)
        return torch.cat((self.w_gate.weight.to(dtype), self.w_up.weight.to(dtype)), dim=0)

    def forward(
        self,
        x: torch.Tensor,
        *,
        precomputed_gate_up_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export():
            w_gu = (
                precomputed_gate_up_w
                if precomputed_gate_up_w is not None
                else self.fused_gate_up_weight(x.dtype)
            )
            gu = _linear_op(x, w_gu, self.use_fp8_linear)
            gate, up = gu.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
            return _linear_op(self.drop(hidden), self.w_down.weight, self.use_fp8_linear)
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.drop(hidden))


class BoardSelfAttention(nn.Module):
    """QK-Norm multi-head self-attention with learned 68x68 spatial/relative bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        seq_len: int = SEQ_LEN,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.attn_bias = nn.Parameter(torch.zeros(1, n_heads, seq_len, seq_len))

        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.use_fp8_linear = False

    def fused_qkv_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.use_fp8_linear:
            return torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
        return torch.cat(
            (
                self.q_proj.weight.to(dtype),
                self.k_proj.weight.to(dtype),
                self.v_proj.weight.to(dtype),
            ),
            dim=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        precomputed_qkv_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape

        if not torch.onnx.is_in_onnx_export():
            w_qkv = (
                precomputed_qkv_w
                if precomputed_qkv_w is not None
                else self.fused_qkv_weight(x.dtype)
            )
            qkv = _linear_op(x, w_qkv, self.use_fp8_linear)
            q, k, v = qkv.chunk(3, dim=-1)
            # Apply QK RMSNorm on contiguous [B, S, H, D_h] before transpose to avoid hidden copies.
            q = self.q_norm(q.view(bsz, seq, self.n_heads, self.d_head)).transpose(1, 2)
            k = self.k_norm(k.view(bsz, seq, self.n_heads, self.d_head)).transpose(1, 2)
            v = v.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)

            drop_p = self.attn_drop.p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=self.attn_bias.to(q.dtype),
                dropout_p=drop_p,
            )
            ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq, dim)
            return self.out_drop(_linear_op(ctx, self.o_proj.weight, self.use_fp8_linear))

        q = self.q_proj(x).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale + self.attn_bias.float()
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.out_drop(self.o_proj(ctx))


class HistoryEncoder(nn.Module):
    """2-layer MLP + positional embedding encoding up to 20 canonical history moves."""

    def __init__(
        self,
        history_feat_dim: int,
        d_model: int,
        history_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(history_feat_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = RMSNorm(d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, history_len, d_model))

    def forward(self, history_feats: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.silu(self.fc1(history_feats))))
        return self.norm(h + self.pos_emb.to(h.dtype))


class HistoryCrossAttention(nn.Module):
    """Pre-LN QK-Norm cross-attention from board/temporal tokens to history tokens.

    Zero-initialized output projection and safe empty-history masking ensure
    exact identity with finite gradients whenever a sample has no move history.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.q_in_norm = RMSNorm(d_model)
        self.kv_in_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.use_fp8_linear = False

    @staticmethod
    def build_safe_mask(
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = history_mask.to(torch.bool)
        has_hist = mask.any(dim=-1)  # [B]
        hist_len = history_mask.shape[1]
        # Keep slot 0 unmasked for empty rows so softmax stays finite, then gate output by 0.
        slot0 = (torch.arange(hist_len, device=history_mask.device) == 0).unsqueeze(0)
        safe_mask = mask | ((~has_hist.unsqueeze(-1)) & slot0)
        return safe_mask, has_hist

    def precompute_kv(
        self,
        hist_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, hist_len, _ = hist_tokens.shape
        kv_in = self.kv_in_norm(hist_tokens)
        if not torch.onnx.is_in_onnx_export():
            if self.use_fp8_linear:
                w_kv = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            else:
                w_kv = torch.cat(
                    (self.k_proj.weight.to(kv_in.dtype), self.v_proj.weight.to(kv_in.dtype)),
                    dim=0,
                )
            kv = _linear_op(kv_in, w_kv, self.use_fp8_linear)
            k, v = kv.chunk(2, dim=-1)
            k = self.k_norm(k.view(bsz, hist_len, self.n_heads, self.d_head)).transpose(1, 2)
            v = v.view(bsz, hist_len, self.n_heads, self.d_head).transpose(1, 2)
            return k, v
        k = self.k_proj(kv_in).view(bsz, hist_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, hist_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_norm(k)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        hist_tokens: torch.Tensor,
        history_mask: torch.Tensor,
        *,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_mask: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape

        if precomputed_mask is not None:
            safe_mask, has_hist = precomputed_mask
        else:
            safe_mask, has_hist = self.build_safe_mask(history_mask)

        q_in = self.q_in_norm(x)

        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            k, v = self.precompute_kv(hist_tokens)

        if not torch.onnx.is_in_onnx_export():
            q = _linear_op(q_in, self.q_proj.weight, self.use_fp8_linear)
            q = self.q_norm(q.view(bsz, seq, self.n_heads, self.d_head)).transpose(1, 2)
            drop_p = self.attn_drop.p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=safe_mask[:, None, None, :],
                dropout_p=drop_p,
            )
            ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq, dim)
            out = self.out_drop(_linear_op(ctx, self.o_proj.weight, self.use_fp8_linear))
            return out * has_hist.to(out.dtype).view(bsz, 1, 1)

        q = self.q_proj(q_in).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)
        q = self.q_norm(q)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e9)
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
        out = self.out_drop(self.o_proj(ctx))
        return out * has_hist.to(out.dtype).view(bsz, 1, 1)


class GABBlock(nn.Module):
    """Pre-LN Global Attention Block with optional history cross-attention and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        *,
        with_history: bool = False,
        seq_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = BoardSelfAttention(d_model, n_heads, seq_len=seq_len, dropout=dropout)
        self.cross_attn = (
            HistoryCrossAttention(d_model, n_heads, dropout) if with_history else None
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        hist_tokens: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        *,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_mask: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_qkv_w: torch.Tensor | None = None,
        precomputed_gate_up_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), precomputed_qkv_w=precomputed_qkv_w)
        if self.cross_attn is not None and hist_tokens is not None and history_mask is not None:
            x = x + self.cross_attn(
                x,
                hist_tokens,
                history_mask,
                precomputed_kv=precomputed_kv,
                precomputed_mask=precomputed_mask,
            )
        x = x + self.ffn(self.norm2(x), precomputed_gate_up_w=precomputed_gate_up_w)
        return x


class TemporalStem(nn.Module):
    """Project the 24-dim temporal vector into 4 tokens: elo_tc, clock, game_state, global_cls."""

    def __init__(self, temporal_feat_dim: int, d_model: int) -> None:
        super().__init__()
        if temporal_feat_dim != TEMPORAL_FEAT_DIM:
            raise ValueError(f"expected temporal_feat_dim={TEMPORAL_FEAT_DIM}, got {temporal_feat_dim}")
        self.elo_tc_proj = nn.Linear(12, d_model)
        self.clock_proj = nn.Linear(6, d_model)
        self.game_state_proj = nn.Linear(6, d_model)
        self.global_cls_proj = nn.Linear(temporal_feat_dim, d_model)
        self.token_emb = nn.Parameter(torch.zeros(1, NUM_TEMPORAL_TOKENS, d_model))
        self.norm = RMSNorm(d_model)

    def forward(self, temporal_feats: torch.Tensor) -> torch.Tensor:
        t_elo_tc = self.elo_tc_proj(temporal_feats[:, 0:12])
        t_clock = self.clock_proj(temporal_feats[:, 12:18])
        t_state = self.game_state_proj(temporal_feats[:, 18:24])
        t_cls = self.global_cls_proj(temporal_feats)
        tokens = torch.stack((t_elo_tc, t_clock, t_state, t_cls), dim=1)
        return self.norm(tokens + self.token_emb.to(tokens.dtype))


class BoardStem(nn.Module):
    """Project (B, 64, 18) square features into (B, 64, d_model) with square embeddings."""

    def __init__(self, square_feat_dim: int, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(square_feat_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.square_emb = nn.Parameter(torch.zeros(1, NUM_BOARD_SQUARES, d_model))
        self.norm = RMSNorm(d_model)

    def forward(self, board_feats: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.silu(self.fc1(board_feats)))
        return self.norm(h + self.square_emb.to(h.dtype))


class FactorizedPolicyHead(nn.Module):
    """Bilinear (from_sq, to_sq) policy head plus rank-8 underpromotion bias."""

    def __init__(self, d_model: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.from_proj = nn.Linear(d_model, head_dim, bias=False)
        self.to_proj = nn.Linear(d_model, head_dim, bias=False)
        self.promo_proj = nn.Linear(d_model, 3, bias=True)

        from_idx = torch.as_tensor(MOVE_FROM_SQUARES, dtype=torch.long)
        to_idx = torch.as_tensor(MOVE_TO_SQUARES, dtype=torch.long)
        promo_idx = torch.as_tensor(MOVE_PROMO_TYPES, dtype=torch.long)
        pair_idx = from_idx * NUM_BOARD_SQUARES + to_idx

        # Slot 0 is zero bias (non-underpromotions); slots 1..24 cover (file 0..7, promo n/b/r).
        promo_slot = torch.where(
            promo_idx > 0,
            1 + (to_idx - 56) * 3 + (promo_idx - 1),
            torch.zeros_like(promo_idx),
        )

        self.register_buffer("MOVE_FROM_IDX", from_idx)
        self.register_buffer("MOVE_TO_IDX", to_idx)
        self.register_buffer("MOVE_PROMO_IDX", promo_idx)
        self.register_buffer("move_pair_idx", pair_idx)
        self.register_buffer("move_promo_slot", promo_slot)

        # Non-persistent sparse underpromotion indices avoid backward zero_slot atomicAdd collisions.
        promo_move_indices = torch.nonzero(promo_slot > 0, as_tuple=False).squeeze(-1)
        promo_rank8_slots = promo_slot[promo_move_indices] - 1
        self.register_buffer("_promo_move_indices", promo_move_indices, persistent=False)
        self.register_buffer("_promo_rank8_slots", promo_rank8_slots, persistent=False)

    def forward(self, sq_h: torch.Tensor) -> torch.Tensor:
        bsz = sq_h.shape[0]
        if not torch.onnx.is_in_onnx_export():
            w_ft = torch.cat(
                (self.from_proj.weight.to(sq_h.dtype), self.to_proj.weight.to(sq_h.dtype)),
                dim=0,
            )
            from_q, to_k = F.linear(sq_h, w_ft).chunk(2, dim=-1)
        else:
            from_q = self.from_proj(sq_h)  # [B, 64, d_pol]
            to_k = self.to_proj(sq_h)  # [B, 64, d_pol]
        pair_logits = torch.matmul(from_q, to_k.transpose(-2, -1)) * self.scale  # [B, 64, 64]
        base_logits = pair_logits.reshape(bsz, NUM_BOARD_SQUARES * NUM_BOARD_SQUARES).index_select(
            1, self.move_pair_idx
        )

        rank8_promo = self.promo_proj(sq_h[:, 56:64, :]).reshape(bsz, 24)
        if not torch.onnx.is_in_onnx_export():
            promo_vals = rank8_promo.index_select(1, self._promo_rank8_slots).to(base_logits.dtype)
            return base_logits.index_add(1, self._promo_move_indices, promo_vals)
        zero_slot = rank8_promo.new_zeros((bsz, 1))
        promo_table = torch.cat((zero_slot, rank8_promo), dim=1)  # [B, 25]
        promo_bias = promo_table.index_select(1, self.move_promo_slot)
        return base_logits + promo_bias


class _OnnxExportWrapper(nn.Module):
    def __init__(self, model: PonderSys1Model) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        board_feats: torch.Tensor,
        temporal_feats: torch.Tensor,
        history_feats: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(
            board_feats,
            temporal_feats,
            history_feats=history_feats,
            history_mask=history_mask,
        )
        return (out.policy_logits, out.wdl_logits, out.resign_logit, out.think_logits)


class PonderSys1Model(nn.Module):
    """Clean-room Pre-LN GAB Chessformer supporting fixed, history, and looped arms."""

    def __init__(self, config: Sys1Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else Sys1Config()
        self.metadata: dict[str, Any] = {}
        cfg = self.config

        self.temporal_stem = TemporalStem(cfg.temporal_feat_dim, cfg.d_model)
        self.board_stem = BoardStem(cfg.square_feat_dim, cfg.d_model)

        self.history_encoder = (
            HistoryEncoder(cfg.history_feat_dim, cfg.d_model, cfg.history_len, cfg.dropout)
            if cfg.uses_history
            else None
        )

        self.blocks = nn.ModuleList(
            [
                GABBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    cfg.dropout,
                    with_history=cfg.uses_history,
                    seq_len=SEQ_LEN,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        if cfg.arm == "looped_gab":
            self.loop_emb = nn.Parameter(torch.zeros(cfg.n_loops, 1, 1, cfg.d_model))
            self.loop_gate = nn.Parameter(torch.zeros(cfg.n_loops, 1, 1, cfg.d_model))
        else:
            self.register_parameter("loop_emb", None)
            self.register_parameter("loop_gate", None)

        self.final_norm = RMSNorm(cfg.d_model)

        self.policy_head = FactorizedPolicyHead(cfg.d_model, cfg.policy_head_dim)

        head_hidden = max(cfg.d_model // 2, 64)
        self.wdl_head = nn.Sequential(
            nn.Linear(cfg.d_model, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 3),
        )
        self.resign_head = nn.Sequential(
            nn.Linear(cfg.d_model, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 1),
        )
        self.think_sq_attn = nn.Linear(cfg.d_model, 1, bias=False)
        self.think_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2 + 2, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.think_bins),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        resid_scale = 1.0 / math.sqrt(2.0 * self.config.effective_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        nn.init.normal_(self.temporal_stem.token_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.board_stem.square_emb, mean=0.0, std=0.02)
        if self.history_encoder is not None:
            nn.init.normal_(self.history_encoder.pos_emb, mean=0.0, std=0.02)
        if self.loop_emb is not None:
            nn.init.normal_(self.loop_emb, mean=0.0, std=0.02)
        if self.loop_gate is not None:
            nn.init.zeros_(self.loop_gate)

        for block in self.blocks:
            nn.init.normal_(block.self_attn.o_proj.weight, mean=0.0, std=0.02 * resid_scale)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=0.02 * resid_scale)
            if block.cross_attn is not None:
                # Zero-init cross-attn output projection so empty/initial history is exact identity.
                nn.init.zeros_(block.cross_attn.o_proj.weight)

    def forward(
        self,
        board_feats: torch.Tensor,
        temporal_feats: torch.Tensor,
        history_feats: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> Sys1Output:
        temp_tokens = self.temporal_stem(temporal_feats)  # [B, 4, D]
        sq_tokens = self.board_stem(board_feats)  # [B, 64, D]
        x = torch.cat((temp_tokens, sq_tokens), dim=1)  # [B, 68, D]

        hist_tokens: torch.Tensor | None = None
        if self.history_encoder is not None and history_feats is not None:
            hist_tokens = self.history_encoder(history_feats)
            if history_mask is None:
                history_mask = torch.ones(
                    history_feats.shape[:2],
                    dtype=torch.bool,
                    device=history_feats.device,
                )

        precomputed_mask: tuple[torch.Tensor, torch.Tensor] | None = None
        if hist_tokens is not None and history_mask is not None:
            precomputed_mask = HistoryCrossAttention.build_safe_mask(history_mask)

        if self.config.arm == "looped_gab":
            assert self.loop_emb is not None and self.loop_gate is not None
            in_onnx = torch.onnx.is_in_onnx_export()
            block_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [
                block.cross_attn.precompute_kv(hist_tokens)
                if (block.cross_attn is not None and hist_tokens is not None)
                else None
                for block in self.blocks
            ]
            block_qkv_ws: list[torch.Tensor | None] = [
                None if in_onnx else block.self_attn.fused_qkv_weight(x.dtype)
                for block in self.blocks
            ]
            block_gu_ws: list[torch.Tensor | None] = [
                None if in_onnx else block.ffn.fused_gate_up_weight(x.dtype)
                for block in self.blocks
            ]
            for loop_idx in range(self.config.n_loops):
                h_in = x
                h = x + self.loop_emb[loop_idx].to(x.dtype)
                for block, kv, qkv_w, gu_w in zip(self.blocks, block_kvs, block_qkv_ws, block_gu_ws):
                    h = block(
                        h,
                        hist_tokens,
                        history_mask,
                        precomputed_kv=kv,
                        precomputed_mask=precomputed_mask,
                        precomputed_qkv_w=qkv_w,
                        precomputed_gate_up_w=gu_w,
                    )
                gate = torch.sigmoid(self.loop_gate[loop_idx].to(x.dtype))
                x = h_in + gate * (h - h_in)
        else:
            for block in self.blocks:
                x = block(
                    x,
                    hist_tokens,
                    history_mask,
                    precomputed_mask=precomputed_mask,
                )

        x = self.final_norm(x)
        global_tok = x[:, 3, :]  # global_cls token [B, D]
        sq_h = x[:, NUM_TEMPORAL_TOKENS:, :]  # 64 board squares [B, 64, D]

        policy_logits = self.policy_head(sq_h)
        wdl_logits = self.wdl_head(global_tok)
        resign_logit = self.resign_head(global_tok).squeeze(-1)

        # Leak-free policy sharpness summary concatenated with board attention pooling.
        sq_w = F.softmax(self.think_sq_attn(sq_h).squeeze(-1).float(), dim=-1).to(sq_h.dtype)
        sq_summary = torch.bmm(sq_w.unsqueeze(1), sq_h).squeeze(1)
        pol_probs = F.softmax(policy_logits.float(), dim=-1)
        pol_max = pol_probs.max(dim=-1, keepdim=True).values.to(sq_h.dtype)
        pol_ent = (
            -(pol_probs * torch.log(pol_probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
        ).to(sq_h.dtype)
        think_in = torch.cat((global_tok, sq_summary, pol_max, pol_ent), dim=-1)
        think_logits = self.think_head(think_in)

        return Sys1Output(
            policy_logits=policy_logits,
            wdl_logits=wdl_logits,
            resign_logit=resign_logit,
            think_logits=think_logits,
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
    ) -> PonderSys1Model:
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        cfg = Sys1Config.from_dict(payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"])
        model.metadata = dict(payload.get("metadata", {}))
        return model

    def export_onnx(
        self,
        path: str | Path,
        *,
        opset_version: int = 17,
    ) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        wrapper = _OnnxExportWrapper(self).eval()
        cfg = self.config

        board_feats = torch.zeros((1, NUM_BOARD_SQUARES, cfg.square_feat_dim), device=device)
        temporal_feats = torch.zeros((1, cfg.temporal_feat_dim), device=device)

        if cfg.uses_history:
            history_feats = torch.zeros((1, cfg.history_len, cfg.history_feat_dim), device=device)
            history_mask = torch.ones((1, cfg.history_len), dtype=torch.bool, device=device)
            args: tuple[torch.Tensor, ...] = (
                board_feats,
                temporal_feats,
                history_feats,
                history_mask,
            )
            input_names = ["board_feats", "temporal_feats", "history_feats", "history_mask"]
            dynamic_axes: dict[str, dict[int, str]] = {
                "board_feats": {0: "batch"},
                "temporal_feats": {0: "batch"},
                "history_feats": {0: "batch"},
                "history_mask": {0: "batch"},
                "policy_logits": {0: "batch"},
                "wdl_logits": {0: "batch"},
                "resign_logit": {0: "batch"},
                "think_logits": {0: "batch"},
            }
        else:
            args = (board_feats, temporal_feats)
            input_names = ["board_feats", "temporal_feats"]
            dynamic_axes = {
                "board_feats": {0: "batch"},
                "temporal_feats": {0: "batch"},
                "policy_logits": {0: "batch"},
                "wdl_logits": {0: "batch"},
                "resign_logit": {0: "batch"},
                "think_logits": {0: "batch"},
            }

        try:
            torch.onnx.export(
                wrapper,
                args,
                str(dest),
                input_names=input_names,
                output_names=["policy_logits", "wdl_logits", "resign_logit", "think_logits"],
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                dynamo=False,
            )
        finally:
            if was_training:
                self.train()
        return dest
