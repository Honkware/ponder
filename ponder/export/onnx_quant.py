from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ponder.eval.adapters.base import BaseAdapter, normalize_legal_probs
from ponder.eval.adapters.ponder_sys1 import (
    load_sys1_model_for_inference,
    unpack_encoded_position,
)
from ponder.eval.forensics import mhpd_error
from ponder.eval.metrics import score_positions, summarize_scores
from ponder.models.sys1.arch import PonderSys1Model
from ponder.models.sys1.encoding import (
    CANONICAL_MOVES,
    MOVE_TO_IDX,
    VOCAB_SIZE,
    canonicalize_move,
    encode_position,
    think_probs_to_seconds,
    uncanonicalize_move,
)
from ponder.schema import CUTOFF_MONTH, EvalPosition, Prediction, read_positions_parquet

ALL_VARIANTS: tuple[str, ...] = ("fp32", "fp16", "int8", "fp8", "w4a16")

_FP8_E4M3_MAX = 448.0


@dataclass(slots=True)
class QuantVariantResult:
    variant: str
    onnx_path: str
    file_size_mb: float
    effective_weight_mb: float
    policy_max_abs_diff: float
    wdl_max_abs_diff: float
    resign_max_abs_diff: float
    think_max_abs_diff: float
    n_eval: int
    top1: float | None
    top5: float | None
    nll: float | None
    mhpd_80_pp: float | None
    wdl_brier: float | None
    think_mae: float | None
    resign_f1: float | None
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    batch_pos_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BundleBudgetReport:
    sys1_mb: float
    sys2_mb: float
    sf_wasm_mb: float
    total_model_mb: float
    total_with_sf_mb: float
    max_bundle_mb: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_quantizable_weight(name: str, tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim >= 2
        and tensor.is_floating_point()
        and tensor.numel() >= 1024
        and not name.endswith(".bias")
    )


def _quantize_e4m3_tensor(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Simulate per-channel E4M3FN weight quantization and return dequantized tensor + packed bytes."""
    wf = w.detach().float()
    flat = wf.reshape(wf.shape[0], -1)
    max_abs = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / _FP8_E4M3_MAX
    scaled = (flat / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).float()
    else:
        # 3-bit mantissa grid approximation when float8_e4m3fn dtype is unavailable.
        abs_s = scaled.abs().clamp_min(1e-6)
        exp = torch.floor(torch.log2(abs_s))
        step = torch.pow(2.0, exp - 3.0)
        q = torch.sign(scaled) * torch.round(abs_s / step) * step
    deq = (q * scale).reshape(wf.shape).to(w.dtype)
    packed_bytes = wf.numel() + wf.shape[0] * 2
    return deq, packed_bytes


def quantize_state_dict_fp8_e4m3(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], float]:
    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for name, tensor in state_dict.items():
        if _is_quantizable_weight(name, tensor):
            deq, nbytes = _quantize_e4m3_tensor(tensor)
            out[name] = deq
            total_bytes += nbytes
        else:
            out[name] = tensor.clone()
            total_bytes += tensor.numel() * 2 if tensor.is_floating_point() else tensor.numel() * tensor.element_size()
    return out, total_bytes / (1024.0 * 1024.0)


def _quantize_w4a16_tensor(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, int]:
    """Symmetric 4-bit groupwise quantization ([-7, 7]) with FP16 per-group scales."""
    wf = w.detach().float()
    flat = wf.reshape(-1)
    orig_n = flat.numel()
    pad = (group_size - (orig_n % group_size)) % group_size
    if pad:
        flat = F.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True)
    scale = (max_abs / 7.0).half().float()
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.round(groups / safe_scale).clamp(-7.0, 7.0)
    deq = (q * scale).reshape(-1)[:orig_n].reshape(wf.shape).to(w.dtype)
    n_groups = groups.shape[0]
    packed_bytes = math.ceil(orig_n / 2) + n_groups * 2
    return deq, packed_bytes


def quantize_state_dict_w4a16(
    state_dict: dict[str, torch.Tensor],
    *,
    group_size: int = 64,
) -> tuple[dict[str, torch.Tensor], float]:
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for name, tensor in state_dict.items():
        if _is_quantizable_weight(name, tensor):
            deq, nbytes = _quantize_w4a16_tensor(tensor, group_size=group_size)
            out[name] = deq
            total_bytes += nbytes
        else:
            out[name] = tensor.clone()
            total_bytes += tensor.numel() * 2 if tensor.is_floating_point() else tensor.numel() * tensor.element_size()
    return out, total_bytes / (1024.0 * 1024.0)


def _compress_onnx_weights_fp16(src_path: Path, dst_path: Path, min_elems: int = 1024) -> Path:
    """Store large FP32 initializers as FP16 with Cast(to=FLOAT) so CPU/WASM ORT runs unchanged."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    graph = model.graph
    cast_nodes: list[onnx.NodeProto] = []
    replaced: dict[str, str] = {}

    for idx, init in enumerate(list(graph.initializer)):
        if init.data_type != TensorProto.FLOAT or init.name in replaced:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elems:
            continue
        orig_name = init.name
        fp16_name = f"{orig_name}__fp16"
        fp16_init = numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
        graph.initializer[idx].CopyFrom(fp16_init)
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[orig_name],
                to=TensorProto.FLOAT,
                name=f"Cast_{orig_name}",
            )
        )
        replaced[orig_name] = fp16_name

    # Remove any graph.input entries that shadowed rewritten initializers.
    kept_inputs = [inp for inp in graph.input if inp.name not in replaced]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    if cast_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def _bump_opset(model: Any, min_opset: int, min_ir: int) -> Any:
    import onnx

    cur_opset = max(
        (int(imp.version) for imp in model.opset_import if imp.domain in ("", "ai.onnx")),
        default=0,
    )
    if cur_opset < min_opset:
        model = onnx.version_converter.convert_version(model, int(min_opset))
    model.ir_version = max(int(model.ir_version), int(min_ir))
    return model


def _compress_onnx_weights_int8(src_path: Path, dst_path: Path, min_elems: int = 1024) -> Path:
    """Store large 2D+ FP32 initializers in-place as symmetric per-channel INT8 + Cast/Mul.

    Compressing initializers in-place preserves weight sharing in looped architectures
    (such as looped_gab) instead of duplicating weights per loop unroll, while Cast+Mul
    lets ONNX Runtime constant-fold dequantization once at session init for <50 ms CPU latency.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    model = _bump_opset(model, min_opset=17, min_ir=8)
    graph = model.graph
    live_names: set[str] = {o.name for o in graph.output}
    for node in graph.node:
        live_names.update(node.input)
    deq_nodes: list[onnx.NodeProto] = []
    extra_inits: list[onnx.TensorProto] = []
    replaced: dict[str, str] = {}

    for idx, init in enumerate(list(graph.initializer)):
        if init.data_type != TensorProto.FLOAT or init.name in replaced or init.name not in live_names:
            continue
        arr = numpy_helper.to_array(init)
        if arr.ndim < 2 or arr.size < min_elems:
            continue
        orig_name = init.name
        flat = arr.reshape(arr.shape[0], -1)
        scales = np.maximum(np.abs(flat).max(axis=1) / 127.0, 1e-8).astype(np.float32)
        bcast = scales.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1))
        q = np.clip(np.round(arr / bcast), -127.0, 127.0).astype(np.int8)

        q_name = f"{orig_name}__int8"
        f_name = f"{orig_name}__int8_f32"
        s_name = f"{orig_name}__int8_scale"
        graph.initializer[idx].CopyFrom(numpy_helper.from_array(q, name=q_name))
        extra_inits.append(numpy_helper.from_array(bcast, name=s_name))
        deq_nodes.append(
            helper.make_node("Cast", inputs=[q_name], outputs=[f_name], to=TensorProto.FLOAT, name=f"CastInt8_{orig_name}")
        )
        deq_nodes.append(
            helper.make_node("Mul", inputs=[f_name, s_name], outputs=[orig_name], name=f"ScaleInt8_{orig_name}")
        )
        replaced[orig_name] = q_name

    graph.initializer.extend(extra_inits)
    kept_inputs = [inp for inp in graph.input if inp.name not in replaced]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    if deq_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(deq_nodes)
        graph.node.extend(existing)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def _compress_onnx_weights_fp8(src_path: Path, dst_path: Path, min_elems: int = 1024) -> Path:
    """Store large 2D+ FP32 initializers in-place as per-channel FLOAT8E4M3FN + Cast/Mul."""
    import ml_dtypes  # type: ignore[import-not-found]
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    model = _bump_opset(model, min_opset=21, min_ir=10)
    graph = model.graph
    deq_nodes: list[onnx.NodeProto] = []
    extra_inits: list[onnx.TensorProto] = []
    replaced: dict[str, str] = {}

    for idx, init in enumerate(list(graph.initializer)):
        if init.data_type != TensorProto.FLOAT or init.name in replaced:
            continue
        arr = numpy_helper.to_array(init)
        if arr.ndim < 2 or arr.size < min_elems:
            continue
        orig_name = init.name
        flat = arr.reshape(arr.shape[0], -1)
        scales = np.maximum(np.abs(flat).max(axis=1) / 448.0, 1e-8).astype(np.float32)
        bcast = scales.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1))
        q = np.clip(arr / bcast, -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)

        q_name = f"{orig_name}__fp8"
        f_name = f"{orig_name}__fp8_f32"
        s_name = f"{orig_name}__fp8_scale"
        t_q = helper.make_tensor(q_name, TensorProto.FLOAT8E4M3FN, list(arr.shape), q.tobytes(), raw=True)
        graph.initializer[idx].CopyFrom(t_q)
        extra_inits.append(numpy_helper.from_array(bcast, name=s_name))
        deq_nodes.append(
            helper.make_node("Cast", inputs=[q_name], outputs=[f_name], to=TensorProto.FLOAT, name=f"CastFp8_{orig_name}")
        )
        deq_nodes.append(
            helper.make_node("Mul", inputs=[f_name, s_name], outputs=[orig_name], name=f"ScaleFp8_{orig_name}")
        )
        replaced[orig_name] = q_name

    graph.initializer.extend(extra_inits)
    kept_inputs = [inp for inp in graph.input if inp.name not in replaced]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    if deq_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(deq_nodes)
        graph.node.extend(existing)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def _pack_signed_int4_bytes(q: np.ndarray) -> bytes:
    """Pack signed int8 values in [-7, 7] into little-endian ONNX TensorProto.INT4 nibbles."""
    flat = (q.reshape(-1) & 0x0F).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


def _compress_onnx_weights_int4(
    src_path: Path,
    dst_path: Path,
    *,
    group_size: int = 64,
    min_elems: int = 1024,
) -> Path:
    """Store large 2D+ FP32 initializers in-place as blockwise packed INT4 + DequantizeLinear."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    model = _bump_opset(model, min_opset=21, min_ir=10)
    graph = model.graph
    dql_nodes: list[onnx.NodeProto] = []
    extra_inits: list[onnx.TensorProto] = []
    replaced: dict[str, str] = {}

    for idx, init in enumerate(list(graph.initializer)):
        if init.data_type != TensorProto.FLOAT or init.name in replaced:
            continue
        arr = numpy_helper.to_array(init)
        if arr.ndim < 2 or arr.size < min_elems:
            continue
        orig_name = init.name
        if arr.ndim == 2 and arr.shape[1] % group_size == 0:
            r, c = arr.shape
            n_blk = c // group_size
            grouped = arr.reshape(r, n_blk, group_size)
            scales = np.maximum(np.abs(grouped).max(axis=2) / 7.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(grouped / scales[:, :, None]), -7.0, 7.0).astype(np.int8).reshape(r, c)
            q_name = f"{orig_name}__int4"
            s_name = f"{orig_name}__int4_scale"
            t_q = helper.make_tensor(
                q_name, TensorProto.INT4, [r, c], _pack_signed_int4_bytes(q), raw=True
            )
            graph.initializer[idx].CopyFrom(t_q)
            extra_inits.append(numpy_helper.from_array(scales, name=s_name))
            dql_nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    inputs=[q_name, s_name],
                    outputs=[orig_name],
                    axis=1,
                    block_size=group_size,
                    name=f"DqlInt4_{orig_name}",
                )
            )
            replaced[orig_name] = q_name
        elif arr.ndim == 2 and arr.shape[0] % group_size == 0:
            r, c = arr.shape
            n_blk = r // group_size
            grouped = arr.reshape(n_blk, group_size, c)
            scales = np.maximum(np.abs(grouped).max(axis=1) / 7.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(grouped / scales[:, None, :]), -7.0, 7.0).astype(np.int8).reshape(r, c)
            q_name = f"{orig_name}__int4"
            s_name = f"{orig_name}__int4_scale"
            t_q = helper.make_tensor(
                q_name, TensorProto.INT4, [r, c], _pack_signed_int4_bytes(q), raw=True
            )
            graph.initializer[idx].CopyFrom(t_q)
            extra_inits.append(numpy_helper.from_array(scales, name=s_name))
            dql_nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    inputs=[q_name, s_name],
                    outputs=[orig_name],
                    axis=0,
                    block_size=group_size,
                    name=f"DqlInt4_{orig_name}",
                )
            )
            replaced[orig_name] = q_name
        else:
            # Non-divisible 2D/4D weights (e.g. stem Conv2d) fall back to per-channel INT8.
            flat = arr.reshape(arr.shape[0], -1)
            scales = np.maximum(np.abs(flat).max(axis=1) / 127.0, 1e-8).astype(np.float32)
            bcast = scales.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1))
            q = np.clip(np.round(arr / bcast), -127.0, 127.0).astype(np.int8)
            zp = np.zeros(arr.shape[0], dtype=np.int8)
            q_name = f"{orig_name}__int8"
            s_name = f"{orig_name}__int8_scale"
            z_name = f"{orig_name}__int8_zp"
            graph.initializer[idx].CopyFrom(numpy_helper.from_array(q, name=q_name))
            extra_inits.append(numpy_helper.from_array(scales, name=s_name))
            extra_inits.append(numpy_helper.from_array(zp, name=z_name))
            dql_nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    inputs=[q_name, s_name, z_name],
                    outputs=[orig_name],
                    axis=0,
                    name=f"DqlInt8_{orig_name}",
                )
            )
            replaced[orig_name] = q_name

    graph.initializer.extend(extra_inits)
    kept_inputs = [inp for inp in graph.input if inp.name not in replaced]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    if dql_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(dql_nodes)
        graph.node.extend(existing)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def _export_w4a16_matmul_nbits(
    src_fp32_path: Path,
    dst_path: Path,
    *,
    group_size: int = 64,
    accuracy_level: int = 4,
) -> Path:
    """Export fused com.microsoft::MatMulNBits mixed W4 (blocks) + INT8 (stems/heads) ONNX."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    model = onnx.load(str(src_fp32_path))
    # Inline no-op Identity nodes (TorchScript inserts them on looped weight-tied blocks)
    # so MatMulNBitsQuantizer sees the weight initializers on every loop iteration.
    graph_outputs = {o.name for o in model.graph.output}
    id_map: dict[str, str] = {}
    kept_nodes = []
    for node in model.graph.node:
        if node.op_type == "Identity" and len(node.input) == 1 and len(node.output) == 1 and node.output[0] not in graph_outputs:
            src_name = node.input[0]
            while src_name in id_map:
                src_name = id_map[src_name]
            id_map[node.output[0]] = src_name
        else:
            kept_nodes.append(node)
    if id_map:
        for node in kept_nodes:
            for idx, inp in enumerate(node.input):
                if inp in id_map:
                    node.input[idx] = id_map[inp]
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)

    # Keep sensitive stems and output heads out of 4-bit; quantize looped GAB blocks + hoisted cross-K/V.
    nodes_to_exclude: list[str] = []
    for node in model.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            joined = " ".join([node.name, *node.input, *node.output])
            is_block = (
                "blocks." in joined
                or "blocks/" in joined
                or "/blocks/" in joined
                or "/k_proj" in node.name
                or "/v_proj" in node.name
            )
            if not is_block and node.name:
                nodes_to_exclude.append(node.name)

    q_cfg = DefaultWeightOnlyQuantConfig(
        block_size=int(group_size),
        is_symmetric=False,
        accuracy_level=int(accuracy_level),
        bits=4,
    )
    quant = MatMulNBitsQuantizer(
        model,
        nodes_to_exclude=nodes_to_exclude if nodes_to_exclude else None,
        algo_config=q_cfg,
    )
    quant.process()

    # Prune dead FP32 initializers left behind by MatMulNBitsQuantizer and dedup weight-tied loops.
    q_graph = quant.model.model.graph
    live_inputs: set[str] = {o.name for o in q_graph.output}
    for node in q_graph.node:
        live_inputs.update(node.input)
    seen_inits: dict[tuple[int, tuple[int, ...], bytes], str] = {}
    alias_map: dict[str, str] = {}
    kept_inits = []
    for init in q_graph.initializer:
        if init.name not in live_inputs:
            continue
        raw = init.raw_data if init.raw_data else init.SerializeToString()
        key = (int(init.data_type), tuple(init.dims), hashlib.sha256(raw).digest())
        if key in seen_inits:
            alias_map[init.name] = seen_inits[key]
        else:
            seen_inits[key] = init.name
            kept_inits.append(init)
    if alias_map:
        for node in q_graph.node:
            for idx, inp in enumerate(node.input):
                if inp in alias_map:
                    node.input[idx] = alias_map[inp]
    del q_graph.initializer[:]
    q_graph.initializer.extend(kept_inits)

    tmp_nbits = dst_path.with_suffix(".tmp_nbits.onnx")
    quant.model.save_model_to_file(str(tmp_nbits), use_external_data_format=False)
    try:
        # Compress remaining FP32 stem/head initializers to per-channel INT8 for <30 MB total bundle.
        _compress_onnx_weights_int8(tmp_nbits, dst_path, min_elems=1024)
    finally:
        if tmp_nbits.exists():
            tmp_nbits.unlink()
    return dst_path


def _export_w4a16_onnx(src_fp32_path: Path, model: PonderSys1Model, dst_path: Path, group_size: int = 64) -> tuple[Path, float]:
    """Export bare-metal MatMulNBits mixed W4/INT8 ONNX; fall back to blockwise INT4 or FP16."""
    try:
        _export_w4a16_matmul_nbits(src_fp32_path, dst_path, group_size=group_size)
        return dst_path, dst_path.stat().st_size / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        _compress_onnx_weights_int4(src_fp32_path, dst_path, group_size=group_size)
        return dst_path, dst_path.stat().st_size / (1024.0 * 1024.0)
    except Exception:
        pass

    q_sd, eff_mb = quantize_state_dict_w4a16(model.state_dict(), group_size=group_size)
    q_model = copy.deepcopy(model).cpu().eval()
    q_model.load_state_dict(q_sd)
    tmp_fp32 = dst_path.with_suffix(".tmp_w4_fp32.onnx")
    q_model.export_onnx(tmp_fp32)
    try:
        _compress_onnx_weights_fp16(tmp_fp32, dst_path)
    finally:
        if tmp_fp32.exists():
            tmp_fp32.unlink()
    return dst_path, eff_mb


def export_quantized_variant(
    model: PonderSys1Model,
    variant: str,
    out_dir: str | Path,
    *,
    stem: str = "ponder_sys1",
    fp32_path: Path | None = None,
    w4_group_size: int = 64,
) -> tuple[Path, float]:
    """Export one precision variant to ONNX and return (onnx_path, effective_weight_mb)."""
    if variant not in ALL_VARIANTS:
        raise ValueError(f"unsupported variant {variant!r}; expected one of {ALL_VARIANTS}")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).cpu().eval()

    base_fp32 = fp32_path if fp32_path is not None else out_root / f"{stem}_fp32.onnx"
    if not base_fp32.exists():
        cpu_model.export_onnx(base_fp32)

    if variant == "fp32":
        size_mb = base_fp32.stat().st_size / (1024.0 * 1024.0)
        return base_fp32, size_mb

    if variant == "fp16":
        dst = out_root / f"{stem}_fp16.onnx"
        _compress_onnx_weights_fp16(base_fp32, dst)
        return dst, dst.stat().st_size / (1024.0 * 1024.0)

    if variant == "int8":
        dst = out_root / f"{stem}_int8.onnx"
        _compress_onnx_weights_int8(base_fp32, dst)
        return dst, dst.stat().st_size / (1024.0 * 1024.0)

    if variant == "fp8":
        dst = out_root / f"{stem}_fp8.onnx"
        try:
            _compress_onnx_weights_fp8(base_fp32, dst)
            return dst, dst.stat().st_size / (1024.0 * 1024.0)
        except Exception:
            q_sd, eff_mb = quantize_state_dict_fp8_e4m3(cpu_model.state_dict())
            q_model = copy.deepcopy(cpu_model)
            q_model.load_state_dict(q_sd)
            tmp = dst.with_suffix(".tmp_fp8_fp32.onnx")
            q_model.export_onnx(tmp)
            try:
                _compress_onnx_weights_fp16(tmp, dst)
            finally:
                if tmp.exists():
                    tmp.unlink()
            return dst, eff_mb

    dst = out_root / f"{stem}_w4a16.onnx"
    return _export_w4a16_onnx(base_fp32, cpu_model, dst, group_size=w4_group_size)


class OnnxSys1Adapter(BaseAdapter):
    """ONNXRuntime inference adapter for exported Ponder System-1 bundles."""

    name: str = "ponder_sys1_onnx"

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        batch_size: int = 128,
        name: str | None = None,
    ) -> None:
        import os
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.batch_size = int(batch_size)
        if name is not None:
            self.name = name
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        try:
            opts.add_session_config_entry("session.set_denormal_as_zero", "1")
            opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
        except Exception:
            pass
        chosen = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=chosen)
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self.uses_history = "history_feats" in self._input_names

    def run_raw(
        self,
        board_feats: np.ndarray,
        temporal_feats: np.ndarray,
        history_feats: np.ndarray | None = None,
        history_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feed: dict[str, np.ndarray] = {
            "board_feats": np.ascontiguousarray(board_feats, dtype=np.float32),
            "temporal_feats": np.ascontiguousarray(temporal_feats, dtype=np.float32),
        }
        if self.uses_history:
            if history_feats is None or history_mask is None:
                raise ValueError("history_feats and history_mask are required by this ONNX model")
            feed["history_feats"] = np.ascontiguousarray(history_feats, dtype=np.float32)
            feed["history_mask"] = np.ascontiguousarray(history_mask, dtype=np.bool_)
        policy, wdl, resign, think = self.session.run(None, feed)
        return (
            np.asarray(policy, dtype=np.float32),
            np.asarray(wdl, dtype=np.float32),
            np.asarray(resign, dtype=np.float32),
            np.asarray(think, dtype=np.float32),
        )

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        out: list[Prediction] = []
        for start in range(0, len(positions), self.batch_size):
            out.extend(self._predict_chunk(positions[start : start + self.batch_size]))
        return out

    def _predict_chunk(self, chunk: list[EvalPosition]) -> list[Prediction]:
        boards: list[chess.Board] = []
        flips: list[bool] = []
        board_list: list[np.ndarray] = []
        temporal_list: list[np.ndarray] = []
        hist_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []

        for pos in chunk:
            boards.append(chess.Board(pos.fen))
            enc = encode_position(pos)
            b_arr, t_arr, h_arr, m_arr, flip = unpack_encoded_position(enc, pos)
            board_list.append(b_arr)
            temporal_list.append(t_arr)
            flips.append(flip)
            if self.uses_history:
                assert h_arr is not None and m_arr is not None
                hist_list.append(h_arr)
                mask_list.append(m_arr)

        policy_logits, wdl_logits, resign_logits, think_logits = self.run_raw(
            np.stack(board_list, axis=0),
            np.stack(temporal_list, axis=0),
            np.stack(hist_list, axis=0) if self.uses_history else None,
            np.stack(mask_list, axis=0) if self.uses_history else None,
        )

        wdl_shift = wdl_logits - wdl_logits.max(axis=-1, keepdims=True)
        wdl_exp = np.exp(wdl_shift)
        wdl_probs_batch = wdl_exp / np.clip(wdl_exp.sum(axis=-1, keepdims=True), 1e-12, None)

        resign_probs_batch = 1.0 / (1.0 + np.exp(-np.clip(resign_logits, -40.0, 40.0)))

        think_shift = think_logits - think_logits.max(axis=-1, keepdims=True)
        think_exp = np.exp(think_shift)
        think_probs_batch = think_exp / np.clip(think_exp.sum(axis=-1, keepdims=True), 1e-12, None)

        preds: list[Prediction] = []
        for idx, (board, flip) in enumerate(zip(boards, flips, strict=True)):
            legal_pairs: list[tuple[str, int]] = []
            for mv in board.legal_moves:
                real_uci = mv.uci()
                canon_uci = canonicalize_move(real_uci, flip)
                move_idx = MOVE_TO_IDX.get(canon_uci)
                if move_idx is not None:
                    unflipped = uncanonicalize_move(CANONICAL_MOVES[move_idx], flip)
                    mapped_uci = real_uci if len(real_uci) == 5 and real_uci.endswith("q") else unflipped
                    legal_pairs.append((mapped_uci, move_idx))

            raw_probs: dict[str, float] = {}
            if legal_pairs:
                row = policy_logits[idx]
                indices = np.array([m_idx for _, m_idx in legal_pairs], dtype=np.int64)
                vals = row[indices]
                vals = vals - vals.max()
                exps = np.exp(vals)
                probs = exps / float(exps.sum())
                for (real_uci, _), p_val in zip(legal_pairs, probs, strict=True):
                    raw_probs[real_uci] = float(p_val)

            move_probs = normalize_legal_probs(board, raw_probs)
            w_row = wdl_probs_batch[idx]
            wdl = (float(w_row[0]), float(w_row[1]), float(w_row[2]))
            resign_prob = float(np.clip(resign_probs_batch[idx], 0.0, 1.0))
            think_s = float(think_probs_to_seconds(think_probs_batch[idx]))
            preds.append(Prediction(move_probs=move_probs, wdl=wdl, think_s=think_s, resign_prob=resign_prob))
        return preds


def _measure_logit_parity(
    ref_model: PonderSys1Model,
    adapter: OnnxSys1Adapter,
    positions: Sequence[EvalPosition],
) -> tuple[float, float, float, float]:
    sample = list(positions[: min(16, len(positions))])
    b_list, t_list, h_list, m_list = [], [], [], []
    for pos in sample:
        b_arr, t_arr, h_arr, m_arr, _ = unpack_encoded_position(encode_position(pos), pos)
        b_list.append(b_arr)
        t_list.append(t_arr)
        if h_arr is not None and m_arr is not None:
            h_list.append(h_arr)
            m_list.append(m_arr)

    b_np = np.stack(b_list, axis=0)
    t_np = np.stack(t_list, axis=0)
    h_np = np.stack(h_list, axis=0) if ref_model.config.uses_history else None
    m_np = np.stack(m_list, axis=0) if ref_model.config.uses_history else None

    with torch.no_grad():
        ref_out = ref_model(
            torch.from_numpy(b_np),
            torch.from_numpy(t_np),
            history_feats=torch.from_numpy(h_np) if h_np is not None else None,
            history_mask=torch.from_numpy(m_np) if m_np is not None else None,
        )
    p_ort, w_ort, r_ort, th_ort = adapter.run_raw(b_np, t_np, h_np, m_np)
    return (
        float(np.max(np.abs(ref_out.policy_logits.numpy() - p_ort))),
        float(np.max(np.abs(ref_out.wdl_logits.numpy() - w_ort))),
        float(np.max(np.abs(ref_out.resign_logit.numpy() - r_ort))),
        float(np.max(np.abs(ref_out.think_logits.numpy() - th_ort))),
    )


def _measure_single_pos_latency_ms(
    adapter: OnnxSys1Adapter,
    positions: Sequence[EvalPosition],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> tuple[float, float, float]:
    pos = positions[0]
    b_arr, t_arr, h_arr, m_arr, _ = unpack_encoded_position(encode_position(pos), pos)
    b_np = b_arr[None, ...]
    t_np = t_arr[None, ...]
    h_np = h_arr[None, ...] if adapter.uses_history and h_arr is not None else None
    m_np = m_arr[None, ...] if adapter.uses_history and m_arr is not None else None

    for _ in range(warmup):
        adapter.run_raw(b_np, t_np, h_np, m_np)
    samples_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        adapter.run_raw(b_np, t_np, h_np, m_np)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(arr.mean()),
    )


def verify_bundle_budget(
    sys1_onnx: str | Path,
    sys2_onnx: str | Path | None = None,
    *,
    sf_wasm_mb: float = 1.2,
    max_bundle_mb: float = 30.0,
) -> BundleBudgetReport:
    sys1_mb = Path(sys1_onnx).stat().st_size / (1024.0 * 1024.0)
    sys2_mb = Path(sys2_onnx).stat().st_size / (1024.0 * 1024.0) if sys2_onnx is not None else 0.0
    total_model_mb = sys1_mb + sys2_mb
    total_with_sf_mb = total_model_mb + sf_wasm_mb
    return BundleBudgetReport(
        sys1_mb=round(sys1_mb, 3),
        sys2_mb=round(sys2_mb, 3),
        sf_wasm_mb=round(sf_wasm_mb, 3),
        total_model_mb=round(total_model_mb, 3),
        total_with_sf_mb=round(total_with_sf_mb, 3),
        max_bundle_mb=round(max_bundle_mb, 3),
        within_budget=total_with_sf_mb <= max_bundle_mb,
    )


def benchmark_quantization_suite(
    model_or_ckpt: PonderSys1Model | str | Path,
    positions: Sequence[EvalPosition],
    out_dir: str | Path,
    *,
    variants: Sequence[str] = ALL_VARIANTS,
    batch_size: int = 128,
    latency_iters: int = 30,
    providers: Sequence[str] | None = None,
    w4_group_size: int = 64,
) -> list[QuantVariantResult]:
    if not positions:
        raise ValueError("positions must be non-empty")
    if isinstance(model_or_ckpt, PonderSys1Model):
        model = copy.deepcopy(model_or_ckpt).cpu().eval()
    else:
        model, _ = load_sys1_model_for_inference(model_or_ckpt, map_location="cpu", use_ema=True)
        model.eval()

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    fp32_path = out_root / "ponder_sys1_fp32.onnx"
    pos_list = list(positions)

    results: list[QuantVariantResult] = []
    for variant in variants:
        onnx_path, eff_mb = export_quantized_variant(
            model,
            variant,
            out_root,
            fp32_path=fp32_path,
            w4_group_size=w4_group_size,
        )
        adapter = OnnxSys1Adapter(onnx_path, providers=providers, batch_size=batch_size, name=f"sys1_{variant}")
        p_diff, w_diff, r_diff, th_diff = _measure_logit_parity(model, adapter, pos_list)
        p50_ms, p95_ms, mean_ms = _measure_single_pos_latency_ms(adapter, pos_list, iters=latency_iters)

        t0 = time.perf_counter()
        preds = adapter.predict_batch(pos_list)
        dt = max(time.perf_counter() - t0, 1e-6)

        scores = score_positions(pos_list, preds)
        summary = summarize_scores(scores)
        move_pos = [p for p in pos_list if not p.target_resign]
        move_pred = [pr for p, pr in zip(pos_list, preds, strict=True) if not p.target_resign]
        mhpd = mhpd_error(move_pos, move_pred, alpha=0.80) if move_pos else None

        results.append(
            QuantVariantResult(
                variant=variant,
                onnx_path=str(onnx_path),
                file_size_mb=round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
                effective_weight_mb=round(eff_mb, 3),
                policy_max_abs_diff=round(p_diff, 6),
                wdl_max_abs_diff=round(w_diff, 6),
                resign_max_abs_diff=round(r_diff, 6),
                think_max_abs_diff=round(th_diff, 6),
                n_eval=len(pos_list),
                top1=summary.top1,
                top5=summary.top5,
                nll=summary.nll,
                mhpd_80_pp=None if mhpd is None else mhpd.abs_error_pp,
                wdl_brier=summary.wdl_brier,
                think_mae=summary.think_mae,
                resign_f1=summary.resign_f1,
                latency_p50_ms=round(p50_ms, 3),
                latency_p95_ms=round(p95_ms, 3),
                latency_mean_ms=round(mean_ms, 3),
                batch_pos_per_s=round(len(pos_list) / dt, 1),
            )
        )
    return results


def format_quant_markdown(results: Sequence[QuantVariantResult]) -> str:
    lines = [
        "| Variant | Disk MB | Eff MB | Top-1 | Top-5 | NLL | mHPD-80 | WDL Brier | Max Policy Diff | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t1 = "-" if r.top1 is None else f"{r.top1 * 100.0:.2f}%"
        t5 = "-" if r.top5 is None else f"{r.top5 * 100.0:.2f}%"
        nll = "-" if r.nll is None else f"{r.nll:.4f}"
        mhpd = "-" if r.mhpd_80_pp is None else f"{r.mhpd_80_pp:.2f}"
        brier = "-" if r.wdl_brier is None else f"{r.wdl_brier:.4f}"
        lines.append(
            f"| {r.variant} | {r.file_size_mb:.2f} | {r.effective_weight_mb:.2f} | {t1} | {t5} | "
            f"{nll} | {mhpd} | {brier} | {r.policy_max_abs_diff:.2e} | {r.latency_p50_ms:.2f} | {r.latency_p95_ms:.2f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export and benchmark quantized Ponder System-1 ONNX bundles.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variants", default=",".join(ALL_VARIANTS))
    p.add_argument("--sys2-onnx", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--latency-iters", type=int, default=30)
    p.add_argument("--cutoff", default=CUTOFF_MONTH)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cutoff = None if str(args.cutoff).lower() == "none" else str(args.cutoff)
    positions = read_positions_parquet(args.eval_parquet, cutoff=cutoff)
    if args.limit is not None:
        positions = positions[: args.limit]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    results = benchmark_quantization_suite(
        args.checkpoint,
        positions,
        args.out_dir,
        variants=variants,
        batch_size=args.batch_size,
        latency_iters=args.latency_iters,
    )
    budgets = {
        r.variant: verify_bundle_budget(r.onnx_path, args.sys2_onnx).to_dict()
        for r in results
    }
    payload = {
        "checkpoint": str(args.checkpoint),
        "eval_parquet": str(args.eval_parquet),
        "n_eval": len(positions),
        "variants": [r.to_dict() for r in results],
        "budgets": budgets,
    }
    md = format_quant_markdown(results)
    print(md, flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
