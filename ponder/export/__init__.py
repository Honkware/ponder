from __future__ import annotations

from typing import Any

from ponder.export.onnx_runtime import (
    OnnxSys1Adapter,
    OnnxSys2Output,
    OnnxSys2Reranker,
)

_QUANT_EXPORTS = {
    "ALL_VARIANTS",
    "BundleBudgetReport",
    "QuantVariantResult",
    "benchmark_quantization_suite",
    "export_quantized_variant",
    "quantize_state_dict_fp8_e4m3",
    "quantize_state_dict_w4a16",
    "verify_bundle_budget",
}

__all__ = [
    "ALL_VARIANTS",
    "BundleBudgetReport",
    "OnnxSys1Adapter",
    "OnnxSys2Output",
    "OnnxSys2Reranker",
    "QuantVariantResult",
    "benchmark_quantization_suite",
    "export_quantized_variant",
    "quantize_state_dict_fp8_e4m3",
    "quantize_state_dict_w4a16",
    "verify_bundle_budget",
]


def __getattr__(name: str) -> Any:
    if name in _QUANT_EXPORTS:
        from ponder.export import onnx_quant

        return getattr(onnx_quant, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
