"""Pure ONNX Runtime inference adapters for Ponder System-1 and System-2 (zero PyTorch dependency)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter, normalize_legal_probs
from ponder.models.sys1.encoding import (
    CANONICAL_MOVES,
    MOVE_TO_IDX,
    canonicalize_move,
    encode_position,
    think_probs_to_seconds,
    uncanonicalize_move,
)
from ponder.schema import EvalPosition, Prediction

STYLE_DIM = 32
_LOG_SCALE_CLIP = 2.0
_NO_INC_MAX_FRAC = 0.35
_NO_INC_MIN_FRAC = 0.05
_FLAG_CRITICAL_CLOCK_S = 3.0
_FLAG_CRITICAL_CAP_S = 0.10
_FLAG_RAMP_END_CLOCK_S = 10.0


def _make_cpu_session_options(threads: int | None = None) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = int(threads) if threads is not None else max(1, (os.cpu_count() or 4) // 2)
    if hasattr(opts, "add_session_config_entry"):
        for key, val in (
            ("session.set_denormal_as_zero", "1"),
            ("session.intra_op.allow_spinning", "1"),
        ):
            try:
                opts.add_session_config_entry(key, val)
            except (RuntimeError, ValueError):
                continue
    return opts


def _unpack_encoded(
    enc: Any,
    pos: EvalPosition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    if isinstance(enc, dict):
        board_feats = enc["board_feats"]
        temporal_feats = enc["temporal_feats"]
        history_feats = enc.get("history_feats")
        history_mask = enc.get("history_mask")
        flip = enc.get("flip")
    else:
        board_feats = enc.board_feats
        temporal_feats = enc.temporal_feats
        history_feats = getattr(enc, "history_feats", None)
        history_mask = getattr(enc, "history_mask", None)
        flip = getattr(enc, "flip", None)

    if flip is None:
        flip = chess.Board(pos.fen).turn == chess.BLACK
    return (
        np.asarray(board_feats, dtype=np.float32),
        np.asarray(temporal_feats, dtype=np.float32),
        None if history_feats is None else np.asarray(history_feats, dtype=np.float32),
        None if history_mask is None else np.asarray(history_mask, dtype=np.bool_),
        bool(flip),
    )


def bounded_think_time_scalar(
    pred_think_s: float,
    log_scale: float,
    budget_frac_logit: float,
    self_clock_s: float,
    tc_inc: float,
) -> float:
    """Scale predicted think time and enforce clock survival ceilings without PyTorch."""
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
            t = (clock - _FLAG_CRITICAL_CLOCK_S) / (_FLAG_RAMP_END_CLOCK_S - _FLAG_CRITICAL_CLOCK_S)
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


class OnnxSys1Adapter(BaseAdapter):
    """ONNXRuntime inference adapter for exported Ponder System-1 bundles."""

    name: str = "ponder_sys1_onnx"

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        batch_size: int = 128,
        threads: int | None = None,
        name: str | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.batch_size = int(batch_size)
        if name is not None:
            self.name = name
        opts = _make_cpu_session_options(threads=threads)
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
            b_arr, t_arr, h_arr, m_arr, flip = _unpack_encoded(enc, pos)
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


@dataclass(frozen=True)
class OnnxSys2Output:
    """Output bundle from OnnxSys2Reranker."""

    logits: np.ndarray
    probs: np.ndarray
    wdl_logits: np.ndarray
    wdl_probs: np.ndarray
    log_scale: np.ndarray
    budget_frac_logit: np.ndarray


class OnnxSys2Reranker:
    """Pure ONNXRuntime wrapper for exported Ponder System-2 reranker bundles."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX System-2 model not found: {self.onnx_path}")
        opts = _make_cpu_session_options(threads=threads)
        chosen = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=chosen)
        self._input_names = [inp.name for inp in self.session.get_inputs()]

    def run_numpy(
        self,
        cand_feats: np.ndarray,
        cand_mask: np.ndarray,
        prior_probs: np.ndarray,
        ctx_feats: np.ndarray,
        *,
        style_vec: np.ndarray | None = None,
        prior_wdl: np.ndarray | None = None,
    ) -> OnnxSys2Output:
        bsz = int(cand_feats.shape[0])
        sty = (
            np.zeros((bsz, STYLE_DIM), dtype=np.float32)
            if style_vec is None
            else np.ascontiguousarray(style_vec, dtype=np.float32)
        )
        pwdl = (
            np.full((bsz, 3), 1.0 / 3.0, dtype=np.float32)
            if prior_wdl is None
            else np.ascontiguousarray(prior_wdl, dtype=np.float32)
        )
        feed = {
            "cand_feats": np.ascontiguousarray(cand_feats, dtype=np.float32),
            "cand_mask": np.ascontiguousarray(cand_mask, dtype=np.bool_),
            "prior_probs": np.ascontiguousarray(prior_probs, dtype=np.float32),
            "ctx_feats": np.ascontiguousarray(ctx_feats, dtype=np.float32),
            "style_vec": sty,
            "prior_wdl": pwdl,
        }
        logits, probs, wdl_logits, wdl_probs, log_scale, budget_frac_logit = self.session.run(None, feed)
        return OnnxSys2Output(
            logits=np.asarray(logits, dtype=np.float32),
            probs=np.asarray(probs, dtype=np.float32),
            wdl_logits=np.asarray(wdl_logits, dtype=np.float32),
            wdl_probs=np.asarray(wdl_probs, dtype=np.float32),
            log_scale=np.asarray(log_scale, dtype=np.float32),
            budget_frac_logit=np.asarray(budget_frac_logit, dtype=np.float32),
        )
