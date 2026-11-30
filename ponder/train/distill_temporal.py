from __future__ import annotations

import argparse
import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pyarrow.parquet as pq
import torch

from ponder.eval.adapters.temporal import (
    TemporalAdapter,
    collate_temporal_batch,
    decode_temporal_outputs,
    encode_temporal_position,
)
from ponder.models.sys1.encoding import MOVE_TO_IDX, canonicalize_move
from ponder.schema import CUTOFF_MONTH
from ponder.train.train_sys1 import (
    _row_to_eval_position,
    build_or_load_encoded_cache,
    check_train_month,
)


def _encode_temporal_slice(positions: list[Any]) -> list[tuple[str, dict[str, np.ndarray]]]:
    out: list[tuple[str, dict[str, np.ndarray]]] = []
    for pos in positions:
        board, feats = encode_temporal_position(pos)
        out.append((board.fen(), feats))
    return out


def _blend_topk(
    allie_idxs: np.ndarray,
    allie_probs: np.ndarray,
    temp_idxs: np.ndarray,
    temp_probs: np.ndarray,
    *,
    allie_weight: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    merged: dict[int, float] = {}
    w_a = float(allie_weight)
    w_t = 1.0 - w_a
    for idx, prob in zip(allie_idxs.tolist(), allie_probs.tolist(), strict=True):
        if idx >= 0 and prob > 0.0:
            merged[idx] = merged.get(idx, 0.0) + w_a * float(prob)
    for idx, prob in zip(temp_idxs.tolist(), temp_probs.tolist(), strict=True):
        if idx >= 0 and prob > 0.0:
            merged[idx] = merged.get(idx, 0.0) + w_t * float(prob)

    out_idxs = np.zeros((top_k,), dtype=np.int16)
    out_probs = np.zeros((top_k,), dtype=np.float16)
    if not merged:
        return out_idxs, out_probs
    ordered = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    total = sum(p for _, p in ordered)
    if total <= 0.0:
        return out_idxs, out_probs
    for j, (idx, prob) in enumerate(ordered):
        out_idxs[j] = int(idx)
        out_probs[j] = np.float16(prob / total)
    return out_idxs, out_probs


def enrich_cache_with_temporal(
    *,
    parquet_path: Path,
    in_cache_path: Path | None,
    out_cache_path: Path,
    checkpoint: str = "marvin_79m_cond_1650k",
    backend: str = "onnx",
    device: str = "cuda",
    batch_size: int = 512,
    encode_workers: int = 6,
    allie_weight: float = 0.55,
    max_month: str = CUTOFF_MONTH,
    token: str | None = None,
    hf_repo: str | None = None,
    hf_path: str | None = None,
    runner: Any | None = None,
) -> Path:
    """Score a pre-cutoff parquet with Temporal-79M and write/enrich a .pt cache.

    Rows that already carry Allie 2.1 teacher distributions are blended into a
    dual-teacher ensemble (`allie_weight * Allie + (1 - allie_weight) * Temporal`).
    Human-only rows receive Temporal-79M's full top-16 policy, WDL, and think time.
    """
    t0 = time.monotonic()
    table = pq.read_table(parquet_path).combine_chunks()
    n = table.num_rows
    if "month" in table.column_names:
        for m in set(table.column("month").to_pylist()):
            if m is not None:
                check_train_month(str(m), max_month)

    if in_cache_path is not None and in_cache_path.exists():
        payload = torch.load(in_cache_path, map_location="cpu", weights_only=True)
        if int(payload["board_feats"].shape[0]) != n:
            raise ValueError(
                f"row count mismatch: parquet={n} vs cache={int(payload['board_feats'].shape[0])}"
            )
    else:
        tmp_base = out_cache_path.with_suffix(".base.pt")
        ds = build_or_load_encoded_cache([parquet_path], tmp_base, max_train_month=max_month, workers=encode_workers)
        payload = ds._data
        del ds
        tmp_base.unlink(missing_ok=True)

    # Materialize EvalPosition rows cleanly from Arrow columns before CUDA init.
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    positions = [_row_to_eval_position({k: cols[k][i] for k in cols}, i) for i in range(n)]
    del cols, table
    gc.collect()

    tm_idx = payload["teacher_move_idxs"].numpy().copy()
    tm_prob = payload["teacher_move_probs"].numpy().copy()
    has_tp = payload["has_teacher_policy"].numpy().copy()
    twdl = payload["teacher_wdl"].numpy().copy()
    has_tw = payload["has_teacher_wdl"].numpy().copy()
    tthink = payload["teacher_think_s"].numpy().copy()
    has_tt = payload["has_teacher_think"].numpy().copy()

    top_k = int(tm_idx.shape[1])
    super_chunk = max(batch_size * 8, 4096)
    blended_count = 0
    filled_count = 0

    # Fork CPU encoder workers before initializing ONNX Runtime CUDA context.
    pool: ProcessPoolExecutor | None = (
        ProcessPoolExecutor(max_workers=encode_workers) if encode_workers > 1 else None
    )
    try:
        adapter = TemporalAdapter(
            checkpoint=checkpoint,
            backend=backend,
            device=device,
            batch_size=batch_size,
            token=token,
            runner=runner,
        )
        run_fn = adapter._ensure_runner()
        has_time_head = adapter.has_time_head
        t_inf = time.monotonic()

        for chunk_start in range(0, n, super_chunk):
            chunk_end = min(chunk_start + super_chunk, n)
            sub_pos = positions[chunk_start:chunk_end]
            n_sub = len(sub_pos)

            if pool is not None:
                slice_sz = max(64, (n_sub + encode_workers - 1) // encode_workers)
                slices = [sub_pos[s : s + slice_sz] for s in range(0, n_sub, slice_sz)]
                encoded_all: list[tuple[str, dict[str, np.ndarray]]] = []
                for part in pool.map(_encode_temporal_slice, slices):
                    encoded_all.extend(part)
            else:
                encoded_all = _encode_temporal_slice(sub_pos)

            for b0 in range(0, n_sub, batch_size):
                b1 = min(b0 + batch_size, n_sub)
                fens_b = [encoded_all[j][0] for j in range(b0, b1)]
                feats_b = [encoded_all[j][1] for j in range(b0, b1)]
                batch = collate_temporal_batch(feats_b)
                (
                    move_logits,
                    wdl_logits,
                    resign_logit,
                    _flag_logit,
                    time_baseline,
                    time_from_logits,
                    time_to_logits,
                    promo_logits,
                ) = run_fn(batch)
                resign_flat = np.asarray(resign_logit, dtype=np.float64).reshape(-1)

                for local_j, fen in enumerate(fens_b):
                    row_idx = chunk_start + b0 + local_j
                    pos = positions[row_idx]
                    board = chess.Board(fen)
                    pred = decode_temporal_outputs(
                        board,
                        move_logits[local_j],
                        wdl_logits[local_j],
                        float(resign_flat[local_j]),
                        time_baseline[local_j],
                        time_from_logits[local_j],
                        time_to_logits[local_j],
                        promo_logits[local_j],
                        has_time_head=has_time_head,
                    )
                    if not pos.target_resign:
                        flip = board.turn == chess.BLACK
                        ordered = sorted(pred.move_probs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
                        t_idxs = np.zeros((top_k,), dtype=np.int16)
                        t_probs = np.zeros((top_k,), dtype=np.float16)
                        valid_sum = 0.0
                        pairs: list[tuple[int, float]] = []
                        for uci, prob in ordered:
                            idx = MOVE_TO_IDX.get(canonicalize_move(uci, flip))
                            if idx is not None and prob > 0.0:
                                pairs.append((int(idx), float(prob)))
                                valid_sum += float(prob)
                        if valid_sum > 0.0:
                            for j, (idx, prob) in enumerate(pairs):
                                t_idxs[j] = idx
                                t_probs[j] = np.float16(prob / valid_sum)

                            if bool(has_tp[row_idx]):
                                b_idxs, b_probs = _blend_topk(
                                    tm_idx[row_idx],
                                    tm_prob[row_idx].astype(np.float32),
                                    t_idxs,
                                    t_probs.astype(np.float32),
                                    allie_weight=allie_weight,
                                    top_k=top_k,
                                )
                                tm_idx[row_idx] = b_idxs
                                tm_prob[row_idx] = b_probs
                                blended_count += 1
                            else:
                                tm_idx[row_idx] = t_idxs
                                tm_prob[row_idx] = t_probs
                                has_tp[row_idx] = True
                                filled_count += 1

                    if pred.wdl is not None:
                        w_vec = np.asarray(pred.wdl, dtype=np.float32)
                        if bool(has_tw[row_idx]):
                            w_vec = allie_weight * twdl[row_idx].astype(np.float32) + (1.0 - allie_weight) * w_vec
                        s = float(w_vec.sum())
                        if s > 0.0:
                            twdl[row_idx] = (w_vec / s).astype(np.float16)
                            has_tw[row_idx] = True

                    if (not pos.target_resign) and pred.think_s is not None and np.isfinite(pred.think_s):
                        th = float(pred.think_s)
                        if bool(has_tt[row_idx]) and np.isfinite(float(tthink[row_idx])):
                            th = allie_weight * float(tthink[row_idx]) + (1.0 - allie_weight) * th
                        tthink[row_idx] = np.float16(max(0.0, th))
                        has_tt[row_idx] = True

            dt_now = max(time.monotonic() - t_inf, 1e-6)
            print(
                f"[distill_temporal] {chunk_end}/{n} ({chunk_end / dt_now:.1f} pos/s, "
                f"blended={blended_count}, filled={filled_count})",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    payload["teacher_move_idxs"] = torch.from_numpy(tm_idx)
    payload["teacher_move_probs"] = torch.from_numpy(tm_prob)
    payload["has_teacher_policy"] = torch.from_numpy(has_tp)
    payload["teacher_wdl"] = torch.from_numpy(twdl)
    payload["has_teacher_wdl"] = torch.from_numpy(has_tw)
    payload["teacher_think_s"] = torch.from_numpy(tthink)
    payload["has_teacher_think"] = torch.from_numpy(has_tt)

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_cache_path.with_suffix(out_cache_path.suffix + ".tmp")
    torch.save(payload, tmp_out)
    tmp_out.replace(out_cache_path)

    dt = max(time.monotonic() - t0, 1e-6)
    size_mb = out_cache_path.stat().st_size / 1e6
    print(
        f"[distill_temporal] wrote {out_cache_path} ({n} rows, {size_mb:.1f} MB, "
        f"blended={blended_count}, filled={filled_count}) in {dt:.1f}s",
        flush=True,
    )

    if hf_repo and hf_path:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(out_cache_path),
            path_in_repo=hf_path,
            repo_id=hf_repo,
            repo_type="dataset",
        )
        print(f"[distill_temporal] uploaded -> {hf_repo}/{hf_path}", flush=True)

    return out_cache_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Enrich or build pre-encoded .pt caches with Temporal-79M soft-logits (blending with Allie 2.1 when present)."
    )
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--in-cache", type=Path, default=None)
    p.add_argument("--out-cache", type=Path, required=True)
    p.add_argument("--checkpoint", default="marvin_79m_cond_1650k")
    p.add_argument("--backend", choices=("onnx", "torch"), default="onnx")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--encode-workers", type=int, default=6)
    p.add_argument("--allie-weight", type=float, default=0.55)
    p.add_argument("--max-month", default=CUTOFF_MONTH)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--hf-path", default=None)
    args = p.parse_args(argv)
    token = os.environ.get("HF_TOKEN") or None
    enrich_cache_with_temporal(
        parquet_path=args.parquet,
        in_cache_path=args.in_cache,
        out_cache_path=args.out_cache,
        checkpoint=args.checkpoint,
        backend=args.backend,
        device=args.device,
        batch_size=args.batch_size,
        encode_workers=args.encode_workers,
        allie_weight=args.allie_weight,
        max_month=args.max_month,
        token=token,
        hf_repo=args.hf_repo,
        hf_path=args.hf_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
