from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

# Quintic Newton-Schulz coefficients for 5-step polar orthogonalization.
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

_NON_MUON_NAME_TOKENS = (
    "embed",
    "embedding",
    "emb",
    "head",
    "norm",
    "ln",
    "bias",
    "classifier",
)


def _ns5_iter(x: torch.Tensor, steps: int, eps: float) -> torch.Tensor:
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    # Scale spectral norm <= 1 so the quintic iteration stays in its convergence basin.
    norm = x.float().norm().clamp_min(eps).to(dtype=x.dtype)
    x = x / norm
    for _ in range(steps):
        a = x @ x.T
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x
    if transposed:
        x = x.T
    return x


_COMPILED_NS5_ITER: Any = None


def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16: bool | None = None,
) -> torch.Tensor:
    """Approximate the polar factor of a 2D matrix via 5 quintic Newton-Schulz steps."""
    global _COMPILED_NS5_ITER
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    if use_bf16 is None:
        use_bf16 = grad.is_cuda

    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32
    x = grad.to(dtype=compute_dtype)

    if grad.is_cuda and hasattr(torch, "compile"):
        if _COMPILED_NS5_ITER is None:
            _COMPILED_NS5_ITER = torch.compile(_ns5_iter, dynamic=True)
        return _COMPILED_NS5_ITER(x, steps, eps)
    return _ns5_iter(x, steps, eps)


def _is_non_muon_name(name: str) -> bool:
    parts = name.lower().replace("-", "_").split(".")
    for part in parts:
        if part in _NON_MUON_NAME_TOKENS:
            return True
        subparts = part.split("_")
        if any(tok in ("embed", "embedding", "emb", "head", "norm") for tok in subparts):
            return True
    return False


def partition_model_params(
    model: nn.Module,
    *,
    min_muon_dim: int = 64,
    extra_adam_names: Iterable[str] = (),
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable model parameters into (muon_2d, adam_decay, adam_no_decay)."""
    excluded_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            for param in module.parameters(recurse=False):
                excluded_ids.add(id(param))

    extra_set = {n.lower() for n in extra_adam_names}
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)

        is_excluded = (
            pid in excluded_ids
            or _is_non_muon_name(name)
            or name.lower() in extra_set
        )
        if param.ndim == 2 and min(param.shape) >= min_muon_dim and not is_excluded:
            muon_params.append(param)
        elif param.ndim >= 2 and not name.endswith(".bias") and "norm" not in name.lower():
            adam_decay.append(param)
        else:
            adam_no_decay.append(param)

    return muon_params, adam_decay, adam_no_decay


def _normuon_step_tensor(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    momentum: float,
    beta2: float,
    weight_decay: float,
    nesterov: bool,
    ns_steps: int,
    eps: float,
    use_bf16: bool | None,
) -> None:
    if len(state) == 0:
        state["step"] = 0
        state["momentum_buffer"] = torch.zeros_like(param, memory_format=torch.preserve_format)
        m, n = param.shape
        v_shape = (m, 1) if m >= n else (1, n)
        state["second_moment"] = torch.zeros(v_shape, dtype=torch.float32, device=param.device)

    state["step"] += 1
    step = int(state["step"])

    buf: torch.Tensor = state["momentum_buffer"]
    buf.lerp_(grad, 1.0 - momentum)
    update = grad.lerp(buf, momentum) if nesterov else buf

    orth = newton_schulz_5(update, steps=ns_steps, eps=eps, use_bf16=use_bf16).float()

    # NorMuon neuron-wise second-moment normalization with Frobenius norm preservation.
    m, n = param.shape
    reduce_dim = -1 if m >= n else -2
    frob_before = orth.norm().clamp_min(eps)

    v_buf: torch.Tensor = state["second_moment"]
    v_cur = orth.square().mean(dim=reduce_dim, keepdim=True)
    v_buf.lerp_(v_cur, 1.0 - beta2)
    v_hat = v_buf / (1.0 - beta2**step)
    orth = orth / (v_hat.sqrt() + eps)

    frob_after = orth.norm().clamp_min(eps)
    orth = orth * (frob_before / frob_after)

    # RMS aspect-ratio norm matching: sqrt(max(m, n) / min(m, n)).
    scale = math.sqrt(max(m, n) / min(m, n))

    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(orth.to(dtype=param.dtype), alpha=-lr * scale)


def _adamw_step_tensor(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    eps: float,
) -> None:
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
        state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)

    state["step"] += 1
    step = int(state["step"])
    beta1, beta2 = betas

    g32 = grad.float()
    exp_avg: torch.Tensor = state["exp_avg"]
    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

    exp_avg.mul_(beta1).add_(g32, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)

    bias_c1 = 1.0 - beta1**step
    bias_c2 = 1.0 - beta2**step
    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
    step_size = lr / bias_c1

    if weight_decay != 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_((exp_avg / denom).to(dtype=param.dtype), alpha=-step_size)


class NorMuon(Optimizer):
    """Standalone NorMuon optimizer for 2D hidden matrix parameters."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        use_bf16: bool | None = None,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must lie in [0, 1), got {momentum}")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"beta2 must lie in [0, 1), got {beta2}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "beta2": beta2,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "eps": eps,
            "use_bf16": use_bf16,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.ndim != 2:
                    raise ValueError(
                        f"NorMuon requires 2D parameters, got shape {tuple(param.shape)}"
                    )
                _normuon_step_tensor(
                    param,
                    param.grad,
                    self.state[param],
                    lr=float(group["lr"]),
                    momentum=float(group["momentum"]),
                    beta2=float(group["beta2"]),
                    weight_decay=float(group["weight_decay"]),
                    nesterov=bool(group["nesterov"]),
                    ns_steps=int(group["ns_steps"]),
                    eps=float(group["eps"]),
                    use_bf16=group["use_bf16"],
                )
        return loss


def _batched_normuon_bucket_core(
    x: torch.Tensor,
    v_stack: torch.Tensor,
    *,
    ns_steps: int,
    beta2: float,
    step: int,
    eps: float,
    reduce_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched quintic Newton-Schulz + NorMuon neuron-wise norm on canonical (B, r, c) matrices."""
    norms = x.float().flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1).to(x.dtype)
    x = x / norms
    for _ in range(ns_steps):
        a = torch.bmm(x, x.transpose(1, 2))
        b = torch.baddbmm(a, a, a, beta=_NS_B, alpha=_NS_C)
        x = torch.baddbmm(x, b, x, beta=_NS_A, alpha=1.0)

    orth = x.float()
    frob_before = orth.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    v_cur = orth.square().mean(dim=reduce_dim, keepdim=True)
    v_new = v_stack.lerp(v_cur, 1.0 - beta2)
    v_hat = v_new / (1.0 - beta2**step)
    orth = orth / (v_hat.sqrt() + eps)
    frob_after = orth.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    orth = orth * (frob_before / frob_after)
    return orth, v_new


_COMPILED_BATCHED_NORMUON: Any = None


def _normuon_step_group_batched(
    params: list[torch.Tensor],
    state_map: dict[Any, dict[str, Any]],
    *,
    lr: float,
    momentum: float,
    beta2: float,
    weight_decay: float,
    nesterov: bool,
    ns_steps: int,
    eps: float,
    use_bf16: bool | None,
) -> None:
    """Execute NorMuon across all active 2D parameters using canonical (min, max) bmm buckets."""
    global _COMPILED_BATCHED_NORMUON
    buckets: dict[tuple[int, int, torch.device, torch.dtype, int], list[tuple[torch.Tensor, torch.Tensor, bool]]] = {}
    for param in params:
        grad = param.grad
        if grad is None:
            continue
        if param.ndim != 2:
            raise ValueError(f"NorMuon requires 2D parameters, got shape {tuple(param.shape)}")
        st = state_map[param]
        if len(st) == 0:
            st["step"] = 0
            st["momentum_buffer"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            m, n = param.shape
            v_shape = (m, 1) if m >= n else (1, n)
            st["second_moment"] = torch.zeros(v_shape, dtype=torch.float32, device=param.device)
        m, n = param.shape
        r, c = (n, m) if m > n else (m, n)
        key = (r, c, param.device, param.dtype, int(st["step"]))
        buckets.setdefault(key, []).append((param, grad, m > n))

    for (r, c, dev, dtype, prev_step), items in buckets.items():
        if len(items) == 1:
            p0, g0, _ = items[0]
            _normuon_step_tensor(
                p0,
                g0,
                state_map[p0],
                lr=lr,
                momentum=momentum,
                beta2=beta2,
                weight_decay=weight_decay,
                nesterov=nesterov,
                ns_steps=ns_steps,
                eps=eps,
                use_bf16=use_bf16,
            )
            continue

        step = prev_step + 1
        p_list = [p for p, _, _ in items]
        g_list = [g for _, g, _ in items]
        buf_list = [state_map[p]["momentum_buffer"] for p in p_list]
        for p in p_list:
            state_map[p]["step"] = step

        torch._foreach_lerp_(buf_list, g_list, 1.0 - momentum)
        if nesterov:
            upd_list = torch._foreach_lerp(g_list, buf_list, momentum)
        else:
            upd_list = buf_list

        bf16_flag = dev.type == "cuda" if use_bf16 is None else bool(use_bf16)
        compute_dtype = torch.bfloat16 if bf16_flag else torch.float32
        x_stack = torch.stack(
            [(u.T if tr else u).to(dtype=compute_dtype) for u, (_, _, tr) in zip(upd_list, items)],
            dim=0,
        )
        v_stack = torch.stack(
            [
                (state_map[p]["second_moment"].T if tr else state_map[p]["second_moment"])
                for p, _, tr in items
            ],
            dim=0,
        )
        reduce_dim = -1 if r == c else -2

        if dev.type == "cuda" and hasattr(torch, "compile"):
            if _COMPILED_BATCHED_NORMUON is None:
                _COMPILED_BATCHED_NORMUON = torch.compile(_batched_normuon_bucket_core, dynamic=True)
            orth_stack, v_new_stack = _COMPILED_BATCHED_NORMUON(
                x_stack,
                v_stack,
                ns_steps=ns_steps,
                beta2=beta2,
                step=step,
                eps=eps,
                reduce_dim=reduce_dim,
            )
        else:
            orth_stack, v_new_stack = _batched_normuon_bucket_core(
                x_stack,
                v_stack,
                ns_steps=ns_steps,
                beta2=beta2,
                step=step,
                eps=eps,
                reduce_dim=reduce_dim,
            )

        orth_typed = orth_stack.to(dtype=dtype)
        orth_list: list[torch.Tensor] = []
        for idx, (p, _, tr) in enumerate(items):
            v_dst = state_map[p]["second_moment"]
            v_dst.copy_(v_new_stack[idx].T if tr else v_new_stack[idx])
            orth_list.append(orth_typed[idx].T if tr else orth_typed[idx])

        scale = math.sqrt(c / r)
        if weight_decay != 0.0:
            torch._foreach_mul_(p_list, 1.0 - lr * weight_decay)
        torch._foreach_add_(p_list, orth_list, alpha=-lr * scale)


class NorMuonAdamW(Optimizer):
    """Unified optimizer routing hidden 2D matrices to NorMuon and other params to AdamW."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        ns_eps: float = 1e-7,
        use_bf16: bool | None = None,
    ) -> None:
        if lr_muon <= 0.0:
            raise ValueError(f"lr_muon must be > 0, got {lr_muon}")
        if lr_adam <= 0.0:
            raise ValueError(f"lr_adam must be > 0, got {lr_adam}")
        defaults = {
            "lr": lr_adam,
            "use_muon": False,
            "momentum": momentum,
            "normuon_beta2": normuon_beta2,
            "betas": adam_betas,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "eps": eps,
            "ns_eps": ns_eps,
            "use_bf16": use_bf16,
        }
        super().__init__(param_groups, defaults)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        adam_weight_decay: float | None = None,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        ns_eps: float = 1e-7,
        min_muon_dim: int = 64,
        use_bf16: bool | None = None,
        extra_adam_names: Iterable[str] = (),
    ) -> NorMuonAdamW:
        muon_params, adam_decay, adam_no_decay = partition_model_params(
            model,
            min_muon_dim=min_muon_dim,
            extra_adam_names=extra_adam_names,
        )
        adam_wd = weight_decay if adam_weight_decay is None else adam_weight_decay
        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append(
                {
                    "name": "muon",
                    "params": muon_params,
                    "use_muon": True,
                    "lr": lr_muon,
                    "base_lr": lr_muon,
                    "weight_decay": weight_decay,
                }
            )
        if adam_decay:
            groups.append(
                {
                    "name": "adam_decay",
                    "params": adam_decay,
                    "use_muon": False,
                    "lr": lr_adam,
                    "base_lr": lr_adam,
                    "weight_decay": adam_wd,
                }
            )
        if adam_no_decay:
            groups.append(
                {
                    "name": "adam_no_decay",
                    "params": adam_no_decay,
                    "use_muon": False,
                    "lr": lr_adam,
                    "base_lr": lr_adam,
                    "weight_decay": 0.0,
                }
            )
        if not groups:
            raise ValueError("model has no trainable parameters")
        return cls(
            groups,
            lr_muon=lr_muon,
            lr_adam=lr_adam,
            momentum=momentum,
            normuon_beta2=normuon_beta2,
            adam_betas=adam_betas,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            ns_eps=ns_eps,
            use_bf16=use_bf16,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            if use_muon:
                momentum = float(group["momentum"])
                beta2 = float(group["normuon_beta2"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                ns_eps = float(group["ns_eps"])
                use_bf16 = group["use_bf16"]
                _normuon_step_group_batched(
                    group["params"],
                    self.state,
                    lr=lr,
                    momentum=momentum,
                    beta2=beta2,
                    weight_decay=weight_decay,
                    nesterov=nesterov,
                    ns_steps=ns_steps,
                    eps=ns_eps,
                    use_bf16=use_bf16,
                )
            else:
                betas = tuple(float(b) for b in group["betas"])
                eps = float(group["eps"])
                beta1, beta2 = betas[0], betas[1]
                # Fast foreach path when all active params share fp32 dtype and same step count.
                fp32_params: list[torch.Tensor] = []
                fp32_grads: list[torch.Tensor] = []
                fp32_m1: list[torch.Tensor] = []
                fp32_m2: list[torch.Tensor] = []
                shared_step: int | None = None
                can_foreach = True
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    st = self.state[param]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
                    if param.dtype != torch.float32 or param.grad.dtype != torch.float32:
                        can_foreach = False
                        break
                    s = int(st["step"])
                    if shared_step is None:
                        shared_step = s
                    elif s != shared_step:
                        can_foreach = False
                        break
                    fp32_params.append(param)
                    fp32_grads.append(param.grad)
                    fp32_m1.append(st["exp_avg"])
                    fp32_m2.append(st["exp_avg_sq"])

                if can_foreach and fp32_params:
                    step = int(shared_step or 0) + 1
                    for param in fp32_params:
                        self.state[param]["step"] = step
                    bias_c1 = 1.0 - beta1**step
                    bias_c2 = 1.0 - beta2**step
                    step_size = lr / bias_c1
                    torch._foreach_mul_(fp32_m1, beta1)
                    torch._foreach_add_(fp32_m1, fp32_grads, alpha=1.0 - beta1)
                    torch._foreach_mul_(fp32_m2, beta2)
                    torch._foreach_addcmul_(fp32_m2, fp32_grads, fp32_grads, value=1.0 - beta2)
                    denom = torch._foreach_sqrt(fp32_m2)
                    torch._foreach_div_(denom, math.sqrt(bias_c2))
                    torch._foreach_add_(denom, eps)
                    if weight_decay != 0.0:
                        torch._foreach_mul_(fp32_params, 1.0 - lr * weight_decay)
                    torch._foreach_addcdiv_(fp32_params, fp32_m1, denom, value=-step_size)
                else:
                    for param in group["params"]:
                        if param.grad is None:
                            continue
                        _adamw_step_tensor(
                            param,
                            param.grad,
                            self.state[param],
                            lr=lr,
                            betas=(beta1, beta2),
                            weight_decay=weight_decay,
                            eps=eps,
                        )
        return loss


class ModelEMA:
    """Exponential moving average of model weights with optional warmup decay ramp."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        device: torch.device | str | None = None,
        no_warmup: bool = False,
    ) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must lie in [0, 1), got {decay}")
        self.decay = float(decay)
        self.no_warmup = bool(no_warmup)
        self.step = 0
        self.device = None if device is None else torch.device(device)
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            t = param.detach().clone()
            if self.device is not None:
                t = t.to(self.device)
            self.shadow[name] = t.float() if t.is_floating_point() else t
        for name, buf in model.named_buffers():
            t = buf.detach().clone()
            if self.device is not None:
                t = t.to(self.device)
            self.shadow[name] = t
        self._cached_model_id: int | None = None
        self._cached_fast_dsts: list[torch.Tensor] = []
        self._cached_fast_srcs: list[torch.Tensor] = []
        self._cached_slow_items: list[tuple[str, torch.Tensor]] = []
        self._cached_fp_bufs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def current_decay(self) -> float:
        if self.no_warmup:
            return self.decay
        return min(self.decay, (1.0 + self.step) / (10.0 + self.step))

    def _rebuild_cache(self, model: nn.Module) -> None:
        fast_dsts: list[torch.Tensor] = []
        fast_srcs: list[torch.Tensor] = []
        slow_items: list[tuple[str, torch.Tensor]] = []
        for name, param in model.named_parameters():
            if name not in self.shadow:
                t = param.detach().clone()
                if self.device is not None:
                    t = t.to(self.device)
                self.shadow[name] = t.float() if t.is_floating_point() else t
            dst = self.shadow[name]
            p_det = param.detach()
            if dst.is_floating_point() and p_det.device == dst.device and p_det.dtype == dst.dtype:
                fast_dsts.append(dst)
                fast_srcs.append(p_det)
            else:
                slow_items.append((name, p_det))
        fp_bufs = [
            (self.shadow[name], buf.detach())
            for name, buf in model.named_buffers()
            if name in self.shadow and buf.is_floating_point()
        ]
        self._cached_model_id = id(model)
        self._cached_fast_dsts = fast_dsts
        self._cached_fast_srcs = fast_srcs
        self._cached_slow_items = slow_items
        self._cached_fp_bufs = fp_bufs

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.current_decay()
        self.step += 1
        if self._cached_model_id != id(model):
            self._rebuild_cache(model)
        if self._cached_fast_dsts:
            torch._foreach_lerp_(self._cached_fast_dsts, self._cached_fast_srcs, 1.0 - d)
        for name, p_det in self._cached_slow_items:
            dst = self.shadow[name]
            if dst.is_floating_point():
                dst.lerp_(p_det.to(device=dst.device, dtype=dst.dtype), 1.0 - d)
            else:
                dst.copy_(p_det.to(device=dst.device, dtype=dst.dtype))
        for dst, b_det in self._cached_fp_bufs:
            dst.copy_(b_det.to(device=dst.device, dtype=dst.dtype))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        for name, buf in model.named_buffers():
            if name in self.shadow:
                buf.copy_(self.shadow[name].to(device=buf.device, dtype=buf.dtype))

    @contextmanager
    def swap_in(self, model: nn.Module) -> Iterator[nn.Module]:
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
            for name, buf in model.named_buffers():
                if name in self.shadow:
                    backup[name] = buf.detach().clone()
                    buf.copy_(self.shadow[name].to(device=buf.device, dtype=buf.dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
                for name, buf in model.named_buffers():
                    if name in backup:
                        buf.copy_(backup[name])

    def ema_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return a model-compatible state_dict populated with EMA tensors."""
        out: dict[str, torch.Tensor] = {}
        for name, tensor in model.state_dict().items():
            if name in self.shadow:
                out[name] = self.shadow[name].to(device="cpu", dtype=tensor.dtype).clone()
            else:
                out[name] = tensor.detach().cpu().clone()
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "step": self.step,
            "shadow": {k: v.detach().cpu().clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.step = int(state["step"])
        loaded_shadow: dict[str, torch.Tensor] = state["shadow"]
        new_shadow: dict[str, torch.Tensor] = {}
        for name, tensor in loaded_shadow.items():
            target_dev = self.device
            if target_dev is None and name in self.shadow:
                target_dev = self.shadow[name].device
            t = tensor.detach().clone()
            if target_dev is not None:
                t = t.to(target_dev)
            new_shadow[name] = t
        self.shadow = new_shadow
