from __future__ import annotations

import argparse
import glob
import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from ponder.eval.adapters.ponder_sys1 import unpack_encoded_position
from ponder.models.sys1.arch import PonderSys1Model, Sys1Config
from ponder.models.sys1.encoding import (
    MOVE_TO_IDX,
    THINK_BIN_CENTERS,
    THINK_BINS,
    VOCAB_SIZE,
    canonicalize_move,
    encode_position,
    think_s_to_bin,
)
from ponder.schema import CUTOFF_MONTH, EvalPosition
from ponder.train.muon import ModelEMA, NorMuonAdamW

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_VALID_ARMS = ("fixed_gab", "history_gab", "looped_gab")
MAX_TEACHER_TOPK = 16


def check_train_month(month: str, max_train_month: str = CUTOFF_MONTH) -> None:
    """Enforce strict pre-cutoff guard: every training row must have month <= max_train_month."""
    if not isinstance(month, str) or not _MONTH_RE.match(month):
        raise ValueError(f"invalid YYYY-MM training month: {month!r}")
    if not isinstance(max_train_month, str) or not _MONTH_RE.match(max_train_month):
        raise ValueError(f"invalid YYYY-MM max_train_month: {max_train_month!r}")
    if month > max_train_month:
        raise ValueError(
            f"pre-cutoff leakage detected: training row month {month!r} > max_train_month {max_train_month!r}"
        )


def _outcome_to_wdl_idx(raw: Any) -> int:
    if raw is None:
        return -100
    val = int(raw)
    if val == 1:
        return 0
    if val == 0:
        return 1
    if val == -1:
        return 2
    raise ValueError(f"unsupported mover_outcome {val!r}; expected -1, 0, or 1")


def resolve_shard_paths(specs: Sequence[str | Path]) -> list[Path]:
    """Expand file paths, directories, and glob patterns into a sorted list of Parquet paths."""
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in specs:
        s = str(raw)
        matches = glob.glob(s)
        candidates = [Path(m) for m in sorted(matches)] if matches else [Path(s)]
        for cand in candidates:
            if cand.is_dir():
                for child in sorted(cand.glob("*.parquet")):
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        paths.append(child)
            elif cand.exists():
                rp = cand.resolve()
                if rp not in seen:
                    seen.add(rp)
                    paths.append(cand)
            else:
                raise FileNotFoundError(f"parquet shard not found: {raw}")
    if not paths:
        raise ValueError("no parquet shards resolved from input specs")
    return paths


def _row_to_eval_position(row: dict[str, Any], index: int) -> EvalPosition:
    return EvalPosition(
        game_id=str(row.get("game_id") or f"row_{index}"),
        month=str(row.get("month") or ""),
        ply=int(row["ply"]),
        fen=str(row["fen"]),
        moves_prefix=tuple(row.get("moves_prefix") or ()),
        clocks_prefix=tuple(float(c) for c in (row.get("clocks_prefix") or ())),
        think_prefix=tuple(float(t) for t in (row.get("think_prefix") or ())),
        target_move=str(row.get("target_move") or ""),
        target_think_s=(
            None if row.get("target_think_s") is None else float(row["target_think_s"])
        ),
        target_resign=bool(row.get("target_resign", False)),
        mover_outcome=int(row["mover_outcome"]),
        self_elo=int(row["self_elo"]),
        opp_elo=int(row["opp_elo"]),
        tc_base=int(row["tc_base"]),
        tc_inc=int(row["tc_inc"]),
        self_clock_before=(
            None if row.get("self_clock_before") is None else float(row["self_clock_before"])
        ),
        opp_clock_before=(
            None if row.get("opp_clock_before") is None else float(row["opp_clock_before"])
        ),
        speed=str(row["speed"]),
        clock_band=row.get("clock_band"),
        think_band=row.get("think_band"),
        under_30s=row.get("under_30s"),
        phase=str(row["phase"]),
        venue=str(row.get("venue", "lichess")),
        is_verified_human=bool(row.get("is_verified_human", True)),
    )


class Sys1ParquetDataset(Dataset[dict[str, torch.Tensor]]):
    """Dataset supporting teacher-distilled Parquet shards, standard EvalPosition shards, or mixed."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        *,
        max_train_month: str | None = CUTOFF_MONTH,
        max_teacher_topk: int = MAX_TEACHER_TOPK,
    ) -> None:
        self.paths = resolve_shard_paths(shard_paths)
        self.max_train_month = max_train_month
        self.max_teacher_topk = int(max_teacher_topk)
        self._cols: list[dict[str, Any]] = []
        self._offsets: list[int] = [0]

        for path in self.paths:
            table = pq.read_table(path).combine_chunks()
            if max_train_month is not None:
                if "month" not in table.column_names:
                    raise ValueError(
                        f"training shard {path} is missing required 'month' column for pre-cutoff guard"
                    )
                for raw_month in set(table["month"].to_pylist()):
                    check_train_month(str(raw_month), max_train_month)
            if table.num_rows > 0:
                self._cols.append({c: table.column(c).chunk(0) for c in table.column_names})
                self._offsets.append(self._offsets[-1] + table.num_rows)

        if self._offsets[-1] == 0:
            raise ValueError("loaded dataset has 0 rows")

    def __len__(self) -> int:
        return self._offsets[-1]

    def _get_row(self, idx: int) -> dict[str, Any]:
        import bisect

        if idx < 0:
            idx += self._offsets[-1]
        if idx < 0 or idx >= self._offsets[-1]:
            raise IndexError(idx)
        t_idx = bisect.bisect_right(self._offsets, idx) - 1
        local_idx = idx - self._offsets[t_idx]
        cols = self._cols[t_idx]
        return {col: arr[local_idx].as_py() for col, arr in cols.items()}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self._get_row(idx)
        pos = _row_to_eval_position(row, idx)
        enc = encode_position(pos)
        board_arr, temporal_arr, hist_arr, mask_arr, flip = unpack_encoded_position(enc, pos)

        if isinstance(enc, dict) and "legal_mask" in enc:
            legal_mask = np.asarray(enc["legal_mask"], dtype=np.bool_)
        else:
            board = chess.Board(pos.fen)
            legal_mask = np.zeros(VOCAB_SIZE, dtype=np.bool_)
            for mv in board.legal_moves:
                c_uci = canonicalize_move(mv.uci(), flip)
                m_idx = MOVE_TO_IDX.get(c_uci)
                if m_idx is not None:
                    legal_mask[m_idx] = True

        target_move_idx = -100
        if not pos.target_resign and pos.target_move:
            c_target = canonicalize_move(pos.target_move, flip)
            m_idx = MOVE_TO_IDX.get(c_target)
            if m_idx is not None and legal_mask[m_idx]:
                target_move_idx = int(m_idx)

        wdl_target = _outcome_to_wdl_idx(row.get("mover_outcome"))
        target_resign = 1.0 if pos.target_resign else 0.0

        target_think_bin = -100
        if not pos.target_resign and pos.target_think_s is not None:
            t_val = float(pos.target_think_s)
            if math.isfinite(t_val) and t_val >= 0.0:
                target_think_bin = int(think_s_to_bin(t_val))

        k = self.max_teacher_topk
        teacher_idxs = np.zeros(k, dtype=np.int64)
        teacher_probs = np.zeros(k, dtype=np.float32)
        has_teacher_policy = False

        raw_t_idxs = row.get("teacher_move_idxs")
        raw_t_ucis = row.get("teacher_move_ucis")
        raw_t_probs = row.get("teacher_move_probs")
        if raw_t_probs and not pos.target_resign and (raw_t_idxs or raw_t_ucis):
            kept_i: list[int] = []
            kept_p: list[float] = []
            if raw_t_idxs:
                for tid, tp in zip(raw_t_idxs, raw_t_probs):
                    if tid is None or tp is None:
                        continue
                    ti = int(tid)
                    pv = float(tp)
                    if 0 <= ti < VOCAB_SIZE and legal_mask[ti] and math.isfinite(pv) and pv > 0.0:
                        kept_i.append(ti)
                        kept_p.append(pv)
                    if len(kept_i) >= k:
                        break
            else:
                assert raw_t_ucis is not None
                for t_uci, tp in zip(raw_t_ucis, raw_t_probs):
                    if not t_uci or tp is None:
                        continue
                    c_uci = canonicalize_move(str(t_uci), flip)
                    ti = MOVE_TO_IDX.get(c_uci)
                    pv = float(tp)
                    if ti is not None and legal_mask[ti] and math.isfinite(pv) and pv > 0.0:
                        kept_i.append(int(ti))
                        kept_p.append(pv)
                    if len(kept_i) >= k:
                        break
            p_sum = sum(kept_p)
            if kept_i and p_sum > 0.0:
                for slot, (ti, pv) in enumerate(zip(kept_i, kept_p, strict=True)):
                    teacher_idxs[slot] = ti
                    teacher_probs[slot] = pv / p_sum
                has_teacher_policy = True

        teacher_wdl = np.full(3, 1.0 / 3.0, dtype=np.float32)
        has_teacher_wdl = False
        raw_t_wdl = row.get("teacher_wdl")
        if raw_t_wdl is not None and len(raw_t_wdl) == 3:
            w_arr = np.asarray(raw_t_wdl, dtype=np.float32)
            if np.all(np.isfinite(w_arr)):
                w_arr = np.maximum(w_arr, 0.0)
                w_sum = float(w_arr.sum())
                if w_sum > 0.0:
                    teacher_wdl = w_arr / w_sum
                    has_teacher_wdl = True

        teacher_think_s = 0.0
        has_teacher_think = False
        raw_t_think = row.get("teacher_think_s")
        if raw_t_think is not None and not pos.target_resign:
            tv = float(raw_t_think)
            if math.isfinite(tv) and tv >= 0.0:
                teacher_think_s = tv
                has_teacher_think = True

        item: dict[str, torch.Tensor] = {
            "board_feats": torch.from_numpy(board_arr),
            "temporal_feats": torch.from_numpy(temporal_arr),
            "legal_mask": torch.from_numpy(legal_mask),
            "target_move_idx": torch.tensor(target_move_idx, dtype=torch.long),
            "wdl_target": torch.tensor(wdl_target, dtype=torch.long),
            "target_resign": torch.tensor(target_resign, dtype=torch.float32),
            "target_think_bin": torch.tensor(target_think_bin, dtype=torch.long),
            "teacher_move_idxs": torch.from_numpy(teacher_idxs),
            "teacher_move_probs": torch.from_numpy(teacher_probs),
            "has_teacher_policy": torch.tensor(has_teacher_policy, dtype=torch.bool),
            "teacher_wdl": torch.from_numpy(teacher_wdl),
            "has_teacher_wdl": torch.tensor(has_teacher_wdl, dtype=torch.bool),
            "teacher_think_s": torch.tensor(teacher_think_s, dtype=torch.float32),
            "has_teacher_think": torch.tensor(has_teacher_think, dtype=torch.bool),
        }
        if hist_arr is not None and mask_arr is not None:
            item["history_feats"] = torch.from_numpy(hist_arr)
            item["history_mask"] = torch.from_numpy(mask_arr)
        return item


_CACHE_DATASET_WORKER: Sys1ParquetDataset | None = None


def _init_cache_worker(shard_paths: tuple[str, ...], max_train_month: str | None) -> None:
    global _CACHE_DATASET_WORKER
    _CACHE_DATASET_WORKER = Sys1ParquetDataset(shard_paths, max_train_month=max_train_month)


def _encode_cache_chunk(bounds: tuple[int, int]) -> dict[str, np.ndarray]:
    assert _CACHE_DATASET_WORKER is not None
    ds = _CACHE_DATASET_WORKER
    start, end = bounds
    n = end - start
    k = ds.max_teacher_topk
    packed_bytes = (VOCAB_SIZE + 7) // 8

    board = np.empty((n, 64, 18), dtype=np.float16)
    temporal = np.empty((n, 24), dtype=np.float16)
    hist = np.zeros((n, 20, 12), dtype=np.float16)
    hmask = np.zeros((n, 20), dtype=np.bool_)
    legal = np.empty((n, packed_bytes), dtype=np.uint8)
    t_move = np.empty((n,), dtype=np.int16)
    wdl = np.empty((n,), dtype=np.int8)
    resign = np.empty((n,), dtype=np.uint8)
    think_bin = np.empty((n,), dtype=np.int16)
    tm_idx = np.empty((n, k), dtype=np.int16)
    tm_prob = np.empty((n, k), dtype=np.float16)
    has_tp = np.empty((n,), dtype=np.bool_)
    twdl = np.empty((n, 3), dtype=np.float16)
    has_tw = np.empty((n,), dtype=np.bool_)
    tthink = np.empty((n,), dtype=np.float16)
    has_tt = np.empty((n,), dtype=np.bool_)

    for offset, idx in enumerate(range(start, end)):
        it = ds[idx]
        board[offset] = it["board_feats"].numpy().astype(np.float16)
        temporal[offset] = it["temporal_feats"].numpy().astype(np.float16)
        if "history_feats" in it:
            hist[offset] = it["history_feats"].numpy().astype(np.float16)
            hmask[offset] = it["history_mask"].numpy()
        legal[offset] = np.packbits(it["legal_mask"].numpy().astype(np.uint8))
        t_move[offset] = int(it["target_move_idx"].item())
        wdl[offset] = int(it["wdl_target"].item())
        resign[offset] = 1 if float(it["target_resign"].item()) > 0.5 else 0
        think_bin[offset] = int(it["target_think_bin"].item())
        tm_idx[offset] = it["teacher_move_idxs"].numpy().astype(np.int16)
        tm_prob[offset] = it["teacher_move_probs"].numpy().astype(np.float16)
        has_tp[offset] = bool(it["has_teacher_policy"].item())
        twdl[offset] = it["teacher_wdl"].numpy().astype(np.float16)
        has_tw[offset] = bool(it["has_teacher_wdl"].item())
        tthink[offset] = float(it["teacher_think_s"].item())
        has_tt[offset] = bool(it["has_teacher_think"].item())

    return {
        "board_feats": board,
        "temporal_feats": temporal,
        "history_feats": hist,
        "history_mask": hmask,
        "legal_mask_packed": legal,
        "target_move_idx": t_move,
        "wdl_target": wdl,
        "target_resign": resign,
        "target_think_bin": think_bin,
        "teacher_move_idxs": tm_idx,
        "teacher_move_probs": tm_prob,
        "has_teacher_policy": has_tp,
        "teacher_wdl": twdl,
        "has_teacher_wdl": has_tw,
        "teacher_think_s": tthink,
        "has_teacher_think": has_tt,
    }


class EncodedSys1Dataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory pre-encoded tensor dataset eliminating Python chess replay during training."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._data = tensors
        self._n = int(tensors["board_feats"].shape[0])

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        d = self._data
        return {
            "board_feats": d["board_feats"][idx],
            "temporal_feats": d["temporal_feats"][idx],
            "history_feats": d["history_feats"][idx],
            "history_mask": d["history_mask"][idx],
            "legal_mask_packed": d["legal_mask_packed"][idx],
            "target_move_idx": d["target_move_idx"][idx],
            "wdl_target": d["wdl_target"][idx],
            "target_resign": d["target_resign"][idx],
            "target_think_bin": d["target_think_bin"][idx],
            "teacher_move_idxs": d["teacher_move_idxs"][idx],
            "teacher_move_probs": d["teacher_move_probs"][idx],
            "has_teacher_policy": d["has_teacher_policy"][idx],
            "teacher_wdl": d["teacher_wdl"][idx],
            "has_teacher_wdl": d["has_teacher_wdl"][idx],
            "teacher_think_s": d["teacher_think_s"][idx],
            "has_teacher_think": d["has_teacher_think"][idx],
        }

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        idx = torch.as_tensor(indices, dtype=torch.long)
        d = self._data
        return {k: v[idx] for k, v in d.items()}


class MultiShardEncodedDataset(Dataset[dict[str, torch.Tensor]]):
    """Multi-shard pre-encoded dataset with vectorized __getitems__ batch gathering."""

    def __init__(self, shards: Sequence[EncodedSys1Dataset]) -> None:
        if not shards:
            raise ValueError("MultiShardEncodedDataset requires at least one shard")
        self._shards = [s._data for s in shards]
        sizes = [len(s) for s in shards]
        self._cum_sizes = torch.tensor(sizes, dtype=torch.long).cumsum(dim=0)
        self._total = int(self._cum_sizes[-1].item())
        self._keys = tuple(self._shards[0].keys())

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += self._total
        shard_id = int(torch.searchsorted(self._cum_sizes, idx, right=True).item())
        base = 0 if shard_id == 0 else int(self._cum_sizes[shard_id - 1].item())
        local = idx - base
        d = self._shards[shard_id]
        return {k: d[k][local] for k in self._keys}

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        idx = torch.as_tensor(indices, dtype=torch.long)
        shard_ids = torch.searchsorted(self._cum_sizes, idx, right=True)
        order = torch.argsort(shard_ids)
        sorted_sids = shard_ids[order]
        sorted_idx = idx[order]
        uniq_sids, counts = torch.unique_consecutive(sorted_sids, return_counts=True)

        sid_list = uniq_sids.tolist()
        cnt_list = counts.tolist()
        local_slices: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
        pos = 0
        for sid, cnt in zip(sid_list, cnt_list):
            base = 0 if sid == 0 else int(self._cum_sizes[sid - 1].item())
            local = sorted_idx[pos : pos + cnt] - base
            local_slices.append((self._shards[sid], local))
            pos += cnt

        if len(local_slices) == 1:
            d, local = local_slices[0]
            return {k: d[k][local] for k in self._keys}
        return {
            k: torch.cat([d[k][local] for d, local in local_slices], dim=0)
            for k in self._keys
        }


def _identity_collate(batch: Any) -> Any:
    return batch


def build_or_load_encoded_cache(
    shard_paths: Sequence[str | Path],
    cache_path: str | Path,
    *,
    max_train_month: str | None = CUTOFF_MONTH,
    workers: int = 0,
) -> EncodedSys1Dataset:
    """Build or load a compact pre-encoded .pt tensor cache for fast multi-arm training."""
    from concurrent.futures import ProcessPoolExecutor
    import os

    dest = Path(cache_path)
    if dest.exists():
        t0 = time.monotonic()
        payload = torch.load(dest, map_location="cpu", weights_only=True)
        n = int(payload["board_feats"].shape[0])
        print(f"[sys1] loaded encoded cache {dest} ({n} rows in {time.monotonic() - t0:.1f}s)", flush=True)
        return EncodedSys1Dataset(payload)

    resolved = tuple(str(p) for p in resolve_shard_paths(shard_paths))
    base_ds = Sys1ParquetDataset(resolved, max_train_month=max_train_month)
    total = len(base_ds)
    t0 = time.monotonic()
    n_workers = workers if workers > 0 else min(os.cpu_count() or 1, 6)
    chunk_size = max(256, min(4096, (total + n_workers * 6 - 1) // (n_workers * 6)))
    bounds = [(s, min(s + chunk_size, total)) for s in range(0, total, chunk_size)]

    global _CACHE_DATASET_WORKER
    if n_workers <= 1 or len(bounds) <= 1:
        _CACHE_DATASET_WORKER = base_ds
        chunks = [_encode_cache_chunk(b) for b in bounds]
        _CACHE_DATASET_WORKER = None
    else:
        import multiprocessing as mp

        chunks = []
        done = 0
        next_log = max(25000, total // 10)
        use_fork = "fork" in mp.get_all_start_methods()
        if use_fork:
            _CACHE_DATASET_WORKER = base_ds
            ctx = mp.get_context("fork")
            ex_ctx = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)
        else:
            del base_ds
            ex_ctx = ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_cache_worker,
                initargs=(resolved, None),
            )
        try:
            with ex_ctx as ex:
                for ch in ex.map(_encode_cache_chunk, bounds):
                    chunks.append(ch)
                    done += int(ch["board_feats"].shape[0])
                    if done >= next_log or done == total:
                        dt_now = max(time.monotonic() - t0, 1e-6)
                        print(
                            f"[sys1] cache {done}/{total} ({done / dt_now:.0f} pos/s)",
                            flush=True,
                        )
                        next_log = done + max(25000, total // 10)
        finally:
            _CACHE_DATASET_WORKER = None

    keys = list(chunks[0].keys())
    merged = {k: torch.from_numpy(np.concatenate([c[k] for c in chunks], axis=0)) for k in keys}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(merged, tmp_dest)
    tmp_dest.replace(dest)
    dt = max(time.monotonic() - t0, 1e-6)
    print(
        f"[sys1] built encoded cache {dest} ({total} rows in {dt:.1f}s, {total / dt:.0f} pos/s)",
        flush=True,
    )
    return EncodedSys1Dataset(merged)


def _normalize_cache_paths(cache_spec: str | Sequence[str | Path] | None) -> tuple[Path, ...]:
    if cache_spec is None:
        return ()
    raw_items = [cache_spec] if isinstance(cache_spec, (str, Path)) else list(cache_spec)
    paths: list[Path] = []
    for item in raw_items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                paths.append(Path(part))
    return tuple(paths)


def load_encoded_caches(cache_paths: Sequence[str | Path]) -> Dataset[dict[str, torch.Tensor]]:
    """Load one or more pre-encoded .pt tensor caches without duplicating memory."""
    from concurrent.futures import ThreadPoolExecutor

    resolved = [Path(raw_path) for raw_path in cache_paths]
    t0 = time.monotonic()

    def _load_one(path: Path) -> EncodedSys1Dataset:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return EncodedSys1Dataset(payload)

    if len(resolved) <= 2:
        datasets = [_load_one(p) for p in resolved]
    else:
        max_workers = min(8, len(resolved))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            datasets = list(pool.map(_load_one, resolved))

    total_rows = sum(len(ds) for ds in datasets)
    dt = max(time.monotonic() - t0, 1e-6)
    print(
        f"[sys1] loaded {len(datasets)} encoded cache(s) ({total_rows} rows in {dt:.1f}s)",
        flush=True,
    )
    if len(datasets) == 1:
        return datasets[0]
    return MultiShardEncodedDataset(datasets)


def load_encoded_caches_contiguous(cache_paths: Sequence[str | Path]) -> dict[str, torch.Tensor]:
    """Load shards into single contiguous tensors at ~1.0x peak RAM via mmap header scan."""
    from concurrent.futures import ThreadPoolExecutor

    resolved = [Path(raw_path) for raw_path in cache_paths]
    if not resolved:
        raise ValueError("cache_paths must not be empty")
    t0 = time.monotonic()

    if len(resolved) == 1:
        merged = torch.load(resolved[0], map_location="cpu", weights_only=True)
    else:
        # Pass 1: mmap-inspect tensor shapes/dtypes without paging shard payloads into RAM.
        meta_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None
        shard_counts: list[int] = []
        mmap_ok = True
        for path in resolved:
            try:
                hdr = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except (RuntimeError, OSError, ValueError):
                mmap_ok = False
                break
            n_rows = int(hdr["board_feats"].shape[0])
            shard_counts.append(n_rows)
            if meta_specs is None:
                meta_specs = {k: (tuple(v.shape[1:]), v.dtype) for k, v in hdr.items()}
            del hdr

        if mmap_ok and meta_specs is not None:
            total_rows_alloc = sum(shard_counts)
            merged = {
                k: torch.empty((total_rows_alloc, *tail_shape), dtype=dtype)
                for k, (tail_shape, dtype) in meta_specs.items()
            }
            offsets: list[tuple[Path, int, int]] = []
            cursor = 0
            for path, n_rows in zip(resolved, shard_counts, strict=True):
                offsets.append((path, cursor, cursor + n_rows))
                cursor += n_rows

            def _copy_shard(item: tuple[Path, int, int]) -> None:
                path, lo, hi = item
                shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                for k, dst in merged.items():
                    dst[lo:hi].copy_(shard[k])
                del shard

            max_workers = min(4, len(offsets))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                list(pool.map(_copy_shard, offsets))
        else:
            raw_list = [torch.load(p, map_location="cpu", weights_only=True) for p in resolved]
            keys = list(raw_list[0].keys())
            merged = {}
            for k in keys:
                parts = [d.pop(k) for d in raw_list]
                merged[k] = torch.cat(parts, dim=0)
                del parts
            raw_list.clear()

    total_rows = int(merged["board_feats"].shape[0])
    total_gib = sum(t.numel() * t.element_size() for t in merged.values()) / (1024**3)
    dt = max(time.monotonic() - t0, 1e-6)
    print(
        f"[sys1] loaded {len(resolved)} cache(s) into contiguous RAM "
        f"({total_rows} rows, {total_gib:.2f} GiB in {dt:.1f}s)",
        flush=True,
    )
    return merged


class _ContiguousRingLoader:
    """Zero-IPC contiguous tensor batch iterator with 2-slot pinned host ring buffer."""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        batch_size: int,
        seed: int,
        pin_memory: bool,
        drop_last: bool = True,
    ) -> None:
        self._data = tensors
        self._n = int(tensors["board_feats"].shape[0])
        self._batch_size = int(batch_size)
        self._pin_memory = bool(pin_memory)
        self._drop_last = bool(drop_last)
        self._gen = torch.Generator()
        self._gen.manual_seed(int(seed))
        self._keys = tuple(tensors.keys())
        # Pre-allocate 2 pinned host batch buffers for zero-allocation async gathers.
        self._ring: list[dict[str, torch.Tensor]] = []
        for _ in range(2):
            slot: dict[str, torch.Tensor] = {}
            for k in self._keys:
                src = tensors[k]
                buf = torch.empty((self._batch_size, *src.shape[1:]), dtype=src.dtype)
                if self._pin_memory:
                    buf = buf.pin_memory()
                slot[k] = buf
            self._ring.append(slot)

    def reseed(self, seed: int) -> None:
        self._gen.manual_seed(int(seed))

    def __len__(self) -> int:
        if self._drop_last and self._n >= self._batch_size:
            return self._n // self._batch_size
        return max(1, (self._n + self._batch_size - 1) // self._batch_size)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        import queue
        import threading

        perm = torch.randperm(self._n, generator=self._gen)
        n_full = self._n // self._batch_size
        n_batches = n_full if (self._drop_last and n_full > 0) else len(self)
        ready_q: queue.Queue[dict[str, torch.Tensor] | None] = queue.Queue(maxsize=1)
        free_q: queue.Queue[int] = queue.Queue()
        free_q.put(0)
        free_q.put(1)
        stop_ev = threading.Event()

        def _producer() -> None:
            try:
                for b_idx in range(n_batches):
                    if stop_ev.is_set():
                        return
                    start = b_idx * self._batch_size
                    end = min(start + self._batch_size, self._n)
                    idx = perm[start:end]
                    if idx.numel() == self._batch_size:
                        slot_id = free_q.get()
                        if stop_ev.is_set():
                            return
                        slot = self._ring[slot_id]
                        for k in self._keys:
                            torch.index_select(self._data[k], 0, idx, out=slot[k])
                        ready_q.put((slot_id, slot))  # type: ignore[arg-type]
                    else:
                        partial = {k: torch.index_select(self._data[k], 0, idx) for k in self._keys}
                        ready_q.put((-1, partial))  # type: ignore[arg-type]
            finally:
                ready_q.put(None)

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                slot_id, batch = item  # type: ignore[misc]
                yield batch
                if slot_id >= 0:
                    free_q.put(slot_id)
        finally:
            stop_ev.set()
            try:
                free_q.put_nowait(0)
            except Exception:
                pass
            worker.join(timeout=5.0)


@dataclass(slots=True, frozen=True)
class TrainSys1Config:
    arm: str = "fixed_gab"
    train_shards: tuple[str, ...] = ()
    val_parquet: str | None = None
    out_dir: str = "runs/sys1"
    steps: int | None = None
    epochs: int = 1
    batch_size: int = 64
    grad_accum: int = 1
    lr_muon: float = 0.02
    lr_adam: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.01
    momentum: float = 0.95
    grad_clip: float = 1.0
    distill_alpha: float = 0.5
    distill_temp: float = 1.0
    wdl_loss_weight: float = 0.25
    resign_loss_weight: float = 0.20
    resign_pos_weight: float = 1.0
    think_loss_weight: float = 0.15
    think_teacher_weight: float = 0.5
    ema_decay: float = 0.999
    ema_no_warmup: bool = False
    freeze_resign_head: bool = False
    select_metric: str = "val_loss"
    bf16: bool = False
    fp16: bool = False
    fp8: bool = False
    num_workers: int = 0
    seed: int = 0
    device: str = "auto"
    max_train_month: str = CUTOFF_MONTH
    val_every: int = 100
    save_every: int = 500
    log_every: int = 20
    resume: str | None = None
    resume_weights_only: bool = False
    compile_model: bool = False
    compile_mode: str = "default"
    contiguous_ram: bool = False
    train_cache: str | tuple[str, ...] | None = None
    val_cache: str | None = None
    hf_repo: str | None = None
    hf_subdir: str | None = None
    d_model: int | None = None
    n_layers: int | None = None
    n_heads: int | None = None
    n_loops: int | None = None
    d_ff: int | None = None
    policy_head_dim: int | None = None
    dropout: float | None = None
    min_muon_dim: int = 64

    def __post_init__(self) -> None:
        if self.arm not in _VALID_ARMS:
            raise ValueError(f"unsupported arm {self.arm!r}; expected one of {_VALID_ARMS}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.steps is not None and self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if not (0.0 <= self.distill_alpha <= 1.0):
            raise ValueError(f"distill_alpha must lie in [0, 1], got {self.distill_alpha}")
        if self.distill_temp <= 0.0:
            raise ValueError(f"distill_temp must be > 0, got {self.distill_temp}")
        if self.resign_pos_weight <= 0.0:
            raise ValueError(f"resign_pos_weight must be > 0, got {self.resign_pos_weight}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must lie in [0, 1), got {self.ema_decay}")
        if self.select_metric not in ("val_loss", "val_move_ce"):
            raise ValueError(f"select_metric must be 'val_loss' or 'val_move_ce', got {self.select_metric!r}")
        if self.dropout is not None and not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {self.dropout}")
        if not _MONTH_RE.match(self.max_train_month):
            raise ValueError(f"invalid max_train_month {self.max_train_month!r}")


def build_sys1_config(cfg: TrainSys1Config) -> Sys1Config:
    base = Sys1Config.for_arm(cfg.arm)
    data = asdict(base)
    if cfg.d_model is not None:
        data["d_model"] = int(cfg.d_model)
        if cfg.n_heads is None and "n_heads" in data:
            n_heads = int(data["n_heads"])
            while n_heads > 1 and data["d_model"] % n_heads != 0:
                n_heads -= 1
            data["n_heads"] = n_heads
        if "d_ff" in data and data["d_ff"] > 4 * data["d_model"]:
            data["d_ff"] = 4 * data["d_model"]
        if "policy_head_dim" in data and data["policy_head_dim"] > data["d_model"]:
            data["policy_head_dim"] = data["d_model"]
    if cfg.n_layers is not None and "n_layers" in data:
        data["n_layers"] = int(cfg.n_layers)
    if cfg.n_heads is not None and "n_heads" in data:
        data["n_heads"] = int(cfg.n_heads)
    if cfg.n_loops is not None and "n_loops" in data:
        data["n_loops"] = int(cfg.n_loops)
    if cfg.d_ff is not None and "d_ff" in data:
        data["d_ff"] = int(cfg.d_ff)
    if cfg.policy_head_dim is not None and "policy_head_dim" in data:
        data["policy_head_dim"] = int(cfg.policy_head_dim)
    if cfg.dropout is not None and "dropout" in data:
        data["dropout"] = float(cfg.dropout)
    return Sys1Config(**data)


def _sys1_loss_tensors(
    policy_logits: torch.Tensor,
    wdl_logits: torch.Tensor,
    resign_logit: torch.Tensor,
    think_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    target_move_idx: torch.Tensor,
    wdl_target: torch.Tensor,
    target_resign: torch.Tensor,
    target_think_bin: torch.Tensor,
    teacher_idxs: torch.Tensor,
    teacher_probs: torch.Tensor,
    has_t_policy: torch.Tensor,
    teacher_wdl: torch.Tensor,
    has_t_wdl: torch.Tensor,
    teacher_think_s: torch.Tensor,
    has_t_think: torch.Tensor,
    bin_centers: torch.Tensor,
    distill_alpha: float,
    distill_temp: float,
    wdl_weight: float,
    resign_weight: float,
    resign_pos_weight: float,
    think_weight: float,
    think_teacher_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Branchless, GPU-sync-free core System-1 loss returning loss tensors."""
    policy_logits = policy_logits.float()
    wdl_logits = wdl_logits.float()
    resign_logit = resign_logit.float().reshape(-1)
    think_logits = think_logits.float()

    target_resign = target_resign.float().reshape(-1)
    teacher_probs = teacher_probs.float()
    teacher_wdl = teacher_wdl.float()
    teacher_think_s = teacher_think_s.float()

    # 1. Policy move loss: single full-vocab log_softmax when temp == 1.0.
    has_any_legal = legal_mask.any(dim=-1, keepdim=True)
    safe_legal_mask = torch.where(has_any_legal, legal_mask, torch.ones_like(legal_mask))
    masked_logits = policy_logits.masked_fill(~safe_legal_mask, -1e9)

    valid_hard_move = target_move_idx >= 0
    safe_target_idx = target_move_idx.clamp(0, VOCAB_SIZE - 1)

    temp = float(distill_temp)
    if temp == 1.0:
        log_q_t = F.log_softmax(masked_logits, dim=-1)
        ce_per_row = torch.where(
            valid_hard_move,
            -log_q_t.gather(1, safe_target_idx.unsqueeze(-1)).squeeze(-1),
            torch.zeros_like(resign_logit),
        )
    else:
        ce_per_row = F.cross_entropy(
            masked_logits,
            target_move_idx,
            ignore_index=-100,
            reduction="none",
        )
        log_q_t = F.log_softmax(masked_logits / temp, dim=-1)

    gathered_log_q = log_q_t.gather(1, teacher_idxs.clamp(0, VOCAB_SIZE - 1))
    t_probs_safe = teacher_probs.clamp_min(0.0)
    kl_terms = torch.where(
        t_probs_safe > 0.0,
        t_probs_safe * (torch.log(t_probs_safe.clamp_min(1e-12)) - gathered_log_q),
        torch.zeros_like(t_probs_safe),
    )
    kl_per_row = kl_terms.sum(dim=-1) * (temp * temp)

    use_soft_move = has_t_policy & (distill_alpha > 0.0) & has_any_legal.squeeze(-1)
    both_move = valid_hard_move & use_soft_move
    hard_only_move = valid_hard_move & (~use_soft_move)
    soft_only_move = (~valid_hard_move) & use_soft_move

    move_per_row = torch.zeros_like(ce_per_row)
    move_per_row = torch.where(
        both_move,
        (1.0 - distill_alpha) * ce_per_row + distill_alpha * kl_per_row,
        move_per_row,
    )
    move_per_row = torch.where(hard_only_move, ce_per_row, move_per_row)
    move_per_row = torch.where(soft_only_move, kl_per_row, move_per_row)

    active_move = valid_hard_move | use_soft_move
    active_move_f = active_move.float()
    move_loss = (move_per_row * active_move_f).sum() / active_move_f.sum().clamp_min(1.0)

    # 2. WDL loss: branchless masked mean over hard CE + soft KL.
    valid_hard_wdl = wdl_target >= 0
    log_q_wdl = F.log_softmax(wdl_logits, dim=-1)
    safe_wdl_target = wdl_target.clamp(0, 2)
    wdl_ce_per_row = torch.where(
        valid_hard_wdl,
        -log_q_wdl.gather(1, safe_wdl_target.unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(resign_logit),
    )
    t_wdl_safe = teacher_wdl.clamp_min(0.0)
    wdl_kl_per_row = torch.where(
        t_wdl_safe > 0.0,
        t_wdl_safe * (torch.log(t_wdl_safe.clamp_min(1e-12)) - log_q_wdl),
        torch.zeros_like(t_wdl_safe),
    ).sum(dim=-1)

    use_soft_wdl = has_t_wdl & (distill_alpha > 0.0)
    wdl_per_row = torch.zeros_like(wdl_ce_per_row)
    wdl_per_row = torch.where(
        valid_hard_wdl & use_soft_wdl,
        (1.0 - distill_alpha) * wdl_ce_per_row + distill_alpha * wdl_kl_per_row,
        wdl_per_row,
    )
    wdl_per_row = torch.where(valid_hard_wdl & (~use_soft_wdl), wdl_ce_per_row, wdl_per_row)
    wdl_per_row = torch.where((~valid_hard_wdl) & use_soft_wdl, wdl_kl_per_row, wdl_per_row)

    active_wdl_f = (valid_hard_wdl | use_soft_wdl).float()
    wdl_loss = (wdl_per_row * active_wdl_f).sum() / active_wdl_f.sum().clamp_min(1.0)

    # 3. Resign loss: exact BCEWithLogitsLoss with configurable pos_weight (no per-step H2D alloc).
    if resign_pos_weight == 1.0:
        resign_loss = F.binary_cross_entropy_with_logits(resign_logit, target_resign)
    else:
        log_sig = F.logsigmoid(resign_logit)
        log_1msig = F.logsigmoid(-resign_logit)
        resign_loss = -(
            float(resign_pos_weight) * target_resign * log_sig
            + (1.0 - target_resign) * log_1msig
        ).mean()

    # 4. Think-time loss: branchless masked CE + Huber on teacher_think_s.
    valid_hard_think = target_think_bin >= 0
    log_q_think = F.log_softmax(think_logits, dim=-1)
    safe_think_bin = target_think_bin.clamp(0, think_logits.shape[-1] - 1)
    think_ce_per_row = torch.where(
        valid_hard_think,
        -log_q_think.gather(1, safe_think_bin.unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(resign_logit),
    )
    valid_think_f = valid_hard_think.float()
    think_ce = (think_ce_per_row * valid_think_f).sum() / valid_think_f.sum().clamp_min(1.0)

    if think_teacher_weight > 0.0:
        think_probs = log_q_think.exp()
        pred_think_s = (think_probs * bin_centers.to(think_probs.device, think_probs.dtype)).sum(dim=-1)
        think_huber_per_row = F.huber_loss(
            torch.log1p(pred_think_s.clamp_min(0.0)),
            torch.log1p(teacher_think_s.clamp_min(0.0)),
            delta=1.0,
            reduction="none",
        )
        has_tt_f = has_t_think.float()
        think_soft = (think_huber_per_row * has_tt_f).sum() / has_tt_f.sum().clamp_min(1.0)
        think_loss = think_ce + float(think_teacher_weight) * think_soft
    else:
        think_soft = think_logits.sum() * 0.0
        think_loss = think_ce

    total = (
        move_loss
        + float(wdl_weight) * wdl_loss
        + float(resign_weight) * resign_loss
        + float(think_weight) * think_loss
    )
    top1_pred = masked_logits.detach().argmax(dim=-1)

    return (
        total,
        move_loss,
        wdl_loss,
        resign_loss,
        think_loss,
        think_soft,
        top1_pred,
        ce_per_row,
        kl_per_row,
        valid_hard_move,
        use_soft_move,
        target_move_idx,
    )


def compute_sys1_loss(
    out: Any,
    batch: dict[str, torch.Tensor],
    *,
    bin_centers: torch.Tensor,
    distill_alpha: float = 0.5,
    distill_temp: float = 1.0,
    wdl_weight: float = 0.25,
    resign_weight: float = 0.20,
    resign_pos_weight: float = 1.0,
    think_weight: float = 0.15,
    think_teacher_weight: float = 0.5,
    return_metrics: bool = True,
    loss_kernel: Any = _sys1_loss_tensors,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-task System-1 loss with optional sparse top-K teacher distillation."""
    (
        total,
        move_loss,
        wdl_loss,
        resign_loss,
        think_loss,
        think_soft,
        top1_pred,
        ce_per_row,
        kl_per_row,
        valid_hard_move,
        use_soft_move,
        target_move_idx,
    ) = loss_kernel(
        out.policy_logits,
        out.wdl_logits,
        out.resign_logit,
        out.think_logits,
        batch["legal_mask"],
        batch["target_move_idx"],
        batch["wdl_target"],
        batch["target_resign"],
        batch["target_think_bin"],
        batch["teacher_move_idxs"],
        batch["teacher_move_probs"],
        batch["has_teacher_policy"],
        batch["teacher_wdl"],
        batch["has_teacher_wdl"],
        batch["teacher_think_s"],
        batch["has_teacher_think"],
        bin_centers,
        float(distill_alpha),
        float(distill_temp),
        float(wdl_weight),
        float(resign_weight),
        float(resign_pos_weight),
        float(think_weight),
        float(think_teacher_weight),
    )

    if not return_metrics:
        return total, {}

    with torch.no_grad():
        valid_f = valid_hard_move.float()
        valid_cnt = valid_f.sum()
        top1_t = ((top1_pred == target_move_idx).float() * valid_f).sum() / valid_cnt.clamp_min(1.0)
        ce_t = (ce_per_row * valid_f).sum() / valid_cnt.clamp_min(1.0)
        soft_f = use_soft_move.float()
        kl_t = (kl_per_row * soft_f).sum() / soft_f.sum().clamp_min(1.0)
        # Single batched GPU->CPU transfer for all scalar logging metrics.
        vals = torch.stack(
            [
                total.detach(),
                move_loss.detach(),
                ce_t,
                kl_t,
                wdl_loss.detach(),
                resign_loss.detach(),
                think_loss.detach(),
                think_soft.detach(),
                top1_t,
            ]
        ).tolist()

    metrics = {
        "loss": float(vals[0]),
        "move_loss": float(vals[1]),
        "move_ce": float(vals[2]),
        "move_kl": float(vals[3]),
        "wdl_loss": float(vals[4]),
        "resign_loss": float(vals[5]),
        "think_loss": float(vals[6]),
        "think_soft": float(vals[7]),
        "top1": float(vals[8]),
    }
    return total, metrics


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    eff_warmup = min(max(0, warmup_steps), max(1, total_steps - 1))
    if step < eff_warmup:
        return float(step + 1) / float(max(1, eff_warmup))
    progress = float(step - eff_warmup) / float(max(1, total_steps - eff_warmup))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _apply_lr_schedule(
    optimizer: NorMuonAdamW,
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_ratio: float,
) -> float:
    mult = _cosine_lr_multiplier(step, total_steps, warmup_steps, min_ratio)
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        group["lr"] = base_lr * mult
    return mult


_BIT_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}
_INPUT_FEAT_KEYS = frozenset({"board_feats", "temporal_feats", "history_feats"})
_FLOAT_KEYS = frozenset(
    {
        "board_feats",
        "temporal_feats",
        "history_feats",
        "target_resign",
        "teacher_move_probs",
        "teacher_wdl",
        "teacher_think_s",
    }
)
_LONG_KEYS = frozenset({"target_move_idx", "wdl_target", "target_think_bin", "teacher_move_idxs"})


def _unpack_legal_mask_batch(packed: torch.Tensor) -> torch.Tensor:
    shifts = _BIT_SHIFTS_CACHE.get(packed.device)
    if shifts is None:
        shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)
        _BIT_SHIFTS_CACHE[packed.device] = shifts
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1)
    return bits[:, :VOCAB_SIZE].bool()


def _move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    use_bf16: bool = False,
) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    moved: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if k == "legal_mask_packed":
            packed = v.to(device, non_blocking=non_blocking)
            moved["legal_mask"] = _unpack_legal_mask_batch(packed)
            continue
        t = v.to(device, non_blocking=non_blocking)
        if use_bf16 and device.type == "cuda" and k in _INPUT_FEAT_KEYS:
            if t.dtype != torch.bfloat16:
                t = t.to(torch.bfloat16)
        elif k in _FLOAT_KEYS and t.dtype != torch.float32:
            t = t.float()
        elif k in _LONG_KEYS and t.dtype != torch.long:
            t = t.long()
        moved[k] = t
    return moved


def _forward_model(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    use_bf16: bool,
    use_fp16: bool = False,
    device: torch.device,
) -> Any:
    hist = batch.get("history_feats")
    mask = batch.get("history_mask")
    if device.type == "cuda" and (use_bf16 or use_fp16):
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.autocast(device_type="cuda", dtype=dtype):
            return model(
                batch["board_feats"],
                batch["temporal_feats"],
                history_feats=hist,
                history_mask=mask,
            )
    return model(
        batch["board_feats"],
        batch["temporal_feats"],
        history_feats=hist,
        history_mask=mask,
    )


@torch.no_grad()
def evaluate_sys1(
    model: PonderSys1Model,
    loader: DataLoader[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    bin_centers: torch.Tensor,
    cfg: TrainSys1Config,
) -> dict[str, float]:
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_move_ce = 0.0
    total_wdl = 0.0
    total_resign = 0.0
    total_think = 0.0
    n_move = 0
    n_top1 = 0
    n_top3 = 0
    n_batches = 0
    n_rows = 0

    for raw_batch in loader:
        batch = _move_batch_to_device(raw_batch, device)
        out = _forward_model(model, batch, use_bf16=cfg.bf16, use_fp16=cfg.fp16, device=device)
        loss, metrics = compute_sys1_loss(
            out,
            batch,
            bin_centers=bin_centers,
            distill_alpha=0.0,
            distill_temp=1.0,
            wdl_weight=cfg.wdl_loss_weight,
            resign_weight=cfg.resign_loss_weight,
            resign_pos_weight=cfg.resign_pos_weight,
            think_weight=cfg.think_loss_weight,
            think_teacher_weight=0.0,
        )
        bs = int(batch["board_feats"].shape[0])
        n_rows += bs
        n_batches += 1
        total_loss += float(loss.item())
        total_move_ce += metrics["move_ce"]
        total_wdl += metrics["wdl_loss"]
        total_resign += metrics["resign_loss"]
        total_think += metrics["think_loss"]

        valid_move = batch["target_move_idx"] >= 0
        if bool(valid_move.any()):
            legal_mask = batch["legal_mask"][valid_move]
            logits = out.policy_logits.float()[valid_move].masked_fill(~legal_mask, -1e9)
            targets = batch["target_move_idx"][valid_move]
            top3 = logits.topk(k=min(3, logits.shape[-1]), dim=-1).indices
            n_move += int(targets.numel())
            n_top1 += int((top3[:, 0] == targets).sum().item())
            n_top3 += int((top3 == targets.unsqueeze(-1)).any(dim=-1).sum().item())

    if was_training:
        model.train()

    denom = max(1, n_batches)
    return {
        "val_loss": total_loss / denom,
        "val_move_ce": total_move_ce / denom,
        "val_wdl_loss": total_wdl / denom,
        "val_resign_loss": total_resign / denom,
        "val_think_loss": total_think / denom,
        "val_top1": float(n_top1 / max(1, n_move)),
        "val_top3": float(n_top3 / max(1, n_move)),
        "val_positions": float(n_rows),
    }


def save_training_checkpoint(
    path: Path,
    *,
    model: PonderSys1Model,
    optimizer: NorMuonAdamW,
    ema: ModelEMA,
    cfg: TrainSys1Config,
    step: int,
    epoch: int,
    best_val_loss: float,
    metrics: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_cfg = (
        model.config.to_dict()
        if hasattr(model.config, "to_dict")
        else asdict(model.config)
    )
    payload = {
        "config": model_cfg,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema": ema.ema_state_dict(model),
        "ema_tracker": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "train_config": asdict(cfg),
        "metadata": {
            "arm": cfg.arm,
            "step": int(step),
            "epoch": int(epoch),
            "max_train_month": cfg.max_train_month,
            "metrics": dict(metrics or {}),
        },
    }
    torch.save(payload, path)
    return path


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def train_sys1(cfg: TrainSys1Config) -> dict[str, Any]:
    """Run multi-task System-1 training and distillation."""
    train_cache_paths = _normalize_cache_paths(cfg.train_cache)
    if not cfg.train_shards and not train_cache_paths:
        raise ValueError("train_shards or train_cache must be provided")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    train_rows = 0
    if train_cache_paths and cfg.contiguous_ram and all(p.exists() for p in train_cache_paths):
        contiguous_tensors = load_encoded_caches_contiguous(train_cache_paths)
        train_rows = int(contiguous_tensors["board_feats"].shape[0])
        train_loader: Any = _ContiguousRingLoader(
            contiguous_tensors,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            pin_memory=(device.type == "cuda"),
            drop_last=(train_rows >= cfg.batch_size),
        )
    else:
        if train_cache_paths:
            if all(p.exists() for p in train_cache_paths):
                train_ds: Dataset[dict[str, torch.Tensor]] = load_encoded_caches(train_cache_paths)
            elif len(train_cache_paths) == 1:
                if not cfg.train_shards:
                    raise ValueError(f"train_shards required to build missing cache {train_cache_paths[0]}")
                train_ds = build_or_load_encoded_cache(
                    cfg.train_shards,
                    train_cache_paths[0],
                    max_train_month=cfg.max_train_month,
                )
            else:
                missing = [str(p) for p in train_cache_paths if not p.exists()]
                raise FileNotFoundError(f"missing pre-encoded train cache(s): {missing}")
        else:
            train_ds = Sys1ParquetDataset(
                cfg.train_shards,
                max_train_month=cfg.max_train_month,
            )
        train_rows = len(train_ds)
        train_is_encoded = isinstance(train_ds, (EncodedSys1Dataset, MultiShardEncodedDataset))
        train_gen = torch.Generator()
        train_gen.manual_seed(cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=(train_rows >= cfg.batch_size),
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            prefetch_factor=(4 if cfg.num_workers > 0 else None),
            collate_fn=(_identity_collate if train_is_encoded else None),
            generator=train_gen,
        )

    val_loader: DataLoader[dict[str, torch.Tensor]] | None = None
    if cfg.val_parquet is not None or (cfg.val_cache is not None and Path(cfg.val_cache).exists()):
        val_cached = cfg.val_cache is not None
        if cfg.val_cache is not None:
            if Path(cfg.val_cache).exists():
                val_ds: Dataset[dict[str, torch.Tensor]] = load_encoded_caches([cfg.val_cache])
            else:
                if cfg.val_parquet is None:
                    raise ValueError(f"val_parquet required to build missing val cache {cfg.val_cache}")
                val_ds = build_or_load_encoded_cache(
                    [cfg.val_parquet],
                    cfg.val_cache,
                    max_train_month=None,
                )
        else:
            assert cfg.val_parquet is not None
            val_ds = Sys1ParquetDataset([cfg.val_parquet], max_train_month=None)
        val_is_encoded = isinstance(val_ds, (EncodedSys1Dataset, MultiShardEncodedDataset))
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0 if val_cached else cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=(_identity_collate if val_is_encoded else None),
        )

    model_cfg = build_sys1_config(cfg)
    model = PonderSys1Model(model_cfg).to(device)
    if cfg.freeze_resign_head:
        for p in model.resign_head.parameters():
            p.requires_grad = False

    if cfg.fp8 and device.type == "cuda":
        from ponder.train.fp8 import set_sys1_fp8_training

        n_fp8 = set_sys1_fp8_training(model, True)
        print(f"[sys1:{cfg.arm}] enabled native sm_120 FP8 on {n_fp8} GAB block modules", flush=True)

    optimizer = NorMuonAdamW.from_model(
        model,
        lr_muon=cfg.lr_muon,
        lr_adam=cfg.lr_adam,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        min_muon_dim=cfg.min_muon_dim,
        use_bf16=(cfg.bf16 and device.type == "cuda"),
    )
    ema = ModelEMA(model, decay=cfg.ema_decay, device=device, no_warmup=cfg.ema_no_warmup)

    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    if cfg.resume is not None:
        ckpt = torch.load(Path(cfg.resume), map_location=device, weights_only=False)
        if cfg.resume_weights_only:
            weights = ckpt["ema"] if isinstance(ckpt.get("ema"), dict) else ckpt["state_dict"]
            model.load_state_dict(weights)
            ema = ModelEMA(model, decay=cfg.ema_decay, device=device, no_warmup=cfg.ema_no_warmup)
        else:
            model.load_state_dict(ckpt["state_dict"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "ema_tracker" in ckpt:
                ema.load_state_dict(ckpt["ema_tracker"])
            elif "ema" in ckpt and isinstance(ckpt["ema"], dict):
                ema.shadow = {
                    k: v.to(device=device, dtype=torch.float32 if v.is_floating_point() else v.dtype)
                    for k, v in ckpt["ema"].items()
                }
            start_step = int(ckpt.get("step", 0))
            start_epoch = int(ckpt.get("epoch", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if start_step > 0:
                resume_seed = int(cfg.seed) + start_step * 9973
                if isinstance(train_loader, _ContiguousRingLoader):
                    train_loader.reseed(resume_seed)
                elif getattr(train_loader, "generator", None) is not None:
                    train_loader.generator.manual_seed(resume_seed)

    train_model: nn.Module = model
    loss_kernel: Any = _sys1_loss_tensors
    if cfg.compile_model and hasattr(torch, "compile"):
        train_model = torch.compile(model, mode=cfg.compile_mode)  # type: ignore[assignment]
        loss_kernel = torch.compile(_sys1_loss_tensors)

    micro_per_epoch = max(1, len(train_loader))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / cfg.grad_accum))
    target_steps = int(cfg.steps) if cfg.steps is not None else int(cfg.epochs * steps_per_epoch)
    bin_centers = torch.as_tensor(THINK_BIN_CENTERS, dtype=torch.float32, device=device)
    if bin_centers.shape != (THINK_BINS,):
        raise ValueError(f"expected THINK_BIN_CENTERS shape ({THINK_BINS},), got {tuple(bin_centers.shape)}")

    use_fp16 = bool(cfg.fp16 and not cfg.bf16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    prefetch_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _iter_device_batches(loader: Any) -> Any:
        if prefetch_stream is None:
            for raw in loader:
                yield _move_batch_to_device(raw, device, use_bf16=cfg.bf16)
            return
        it = iter(loader)
        try:
            raw_next = next(it)
        except StopIteration:
            return
        with torch.cuda.stream(prefetch_stream):
            next_batch = _move_batch_to_device(raw_next, device, use_bf16=cfg.bf16)
        while True:
            torch.cuda.current_stream(device).wait_stream(prefetch_stream)
            curr_batch = next_batch
            for v in curr_batch.values():
                v.record_stream(torch.cuda.current_stream(device))
            try:
                raw_next = next(it)
            except StopIteration:
                yield curr_batch
                return
            with torch.cuda.stream(prefetch_stream):
                next_batch = _move_batch_to_device(raw_next, device, use_bf16=cfg.bf16)
            yield curr_batch

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = start_step
    epoch = start_epoch
    accum_count = 0
    history: list[dict[str, float]] = []
    last_val_metrics: dict[str, float] = {}
    t_start = time.monotonic()

    accum_loss = 0.0
    accum_move = 0.0
    accum_ce = 0.0
    accum_kl = 0.0
    accum_wdl = 0.0
    accum_resign = 0.0
    accum_think = 0.0
    accum_top1 = 0.0

    while global_step < target_steps:
        epoch += 1
        for batch in _iter_device_batches(train_loader):
            if global_step >= target_steps:
                break
            next_step = global_step + 1
            need_metrics = (
                next_step == 1
                or next_step == target_steps
                or (cfg.log_every > 0 and next_step % cfg.log_every == 0)
                or (cfg.save_every > 0 and next_step % cfg.save_every == 0)
            )
            out = _forward_model(train_model, batch, use_bf16=cfg.bf16, use_fp16=use_fp16, device=device)
            loss, m = compute_sys1_loss(
                out,
                batch,
                bin_centers=bin_centers,
                distill_alpha=cfg.distill_alpha,
                distill_temp=cfg.distill_temp,
                wdl_weight=cfg.wdl_loss_weight,
                resign_weight=cfg.resign_loss_weight,
                resign_pos_weight=cfg.resign_pos_weight,
                think_weight=cfg.think_loss_weight,
                think_teacher_weight=cfg.think_teacher_weight,
                return_metrics=need_metrics,
                loss_kernel=loss_kernel,
            )
            scaler.scale(loss / cfg.grad_accum).backward()

            accum_count += 1
            if need_metrics:
                accum_loss += m["loss"]
                accum_move += m["move_loss"]
                accum_ce += m["move_ce"]
                accum_kl += m["move_kl"]
                accum_wdl += m["wdl_loss"]
                accum_resign += m["resign_loss"]
                accum_think += m["think_loss"]
                accum_top1 += m["top1"]

            if accum_count < cfg.grad_accum:
                continue

            lr_mult = _apply_lr_schedule(
                optimizer,
                global_step,
                target_steps,
                cfg.warmup_steps,
                cfg.min_lr_ratio,
            )
            if use_fp16:
                scaler.unscale_(optimizer)
            if cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)

            global_step += 1
            step_record: dict[str, float] = {}
            if need_metrics:
                inv = 1.0 / float(accum_count)
                step_record = {
                    "step": float(global_step),
                    "epoch": float(epoch),
                    "loss": accum_loss * inv,
                    "move_loss": accum_move * inv,
                    "move_ce": accum_ce * inv,
                    "move_kl": accum_kl * inv,
                    "wdl_loss": accum_wdl * inv,
                    "resign_loss": accum_resign * inv,
                    "think_loss": accum_think * inv,
                    "top1": accum_top1 * inv,
                    "lr_mult": lr_mult,
                    "elapsed_s": time.monotonic() - t_start,
                }
                history.append(step_record)

            accum_count = 0
            accum_loss = 0.0
            accum_move = 0.0
            accum_ce = 0.0
            accum_kl = 0.0
            accum_wdl = 0.0
            accum_resign = 0.0
            accum_think = 0.0
            accum_top1 = 0.0

            if cfg.log_every > 0 and (global_step % cfg.log_every == 0 or global_step == 1 or global_step == target_steps):
                _append_jsonl(metrics_path, {"event": "train", **step_record})
                rate = max(1, global_step - start_step) / max(step_record["elapsed_s"], 1e-6)
                print(
                    f"[sys1:{cfg.arm}] step {global_step}/{target_steps} "
                    f"loss={step_record['loss']:.4f} ce={step_record['move_ce']:.4f} "
                    f"top1={step_record['top1'] * 100.0:.2f}% ({rate:.1f} step/s)",
                    flush=True,
                )

            if val_loader is not None and cfg.val_every > 0 and (
                global_step % cfg.val_every == 0 or global_step == target_steps
            ):
                if cfg.fp8 and device.type == "cuda":
                    from ponder.train.fp8 import set_sys1_fp8_training

                    set_sys1_fp8_training(model, False)
                try:
                    with ema.swap_in(model):
                        last_val_metrics = evaluate_sys1(
                            model,
                            val_loader,
                            device=device,
                            bin_centers=bin_centers,
                            cfg=cfg,
                        )
                finally:
                    if cfg.fp8 and device.type == "cuda":
                        from ponder.train.fp8 import set_sys1_fp8_training

                        set_sys1_fp8_training(model, True)
                _append_jsonl(
                    metrics_path,
                    {"event": "val", "step": global_step, "epoch": epoch, **last_val_metrics},
                )
                print(
                    f"[sys1:{cfg.arm}] val@{global_step} "
                    f"loss={last_val_metrics['val_loss']:.4f} nll={last_val_metrics['val_move_ce']:.4f} "
                    f"top1={last_val_metrics['val_top1'] * 100.0:.2f}% "
                    f"wdl={last_val_metrics['val_wdl_loss']:.4f} resign={last_val_metrics['val_resign_loss']:.4f}",
                    flush=True,
                )
                sel_val = float(last_val_metrics.get(cfg.select_metric, last_val_metrics["val_loss"]))
                if sel_val < best_val_loss:
                    best_val_loss = sel_val
                    best_path = save_training_checkpoint(
                        out_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        ema=ema,
                        cfg=cfg,
                        step=global_step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        metrics=last_val_metrics,
                    )
                    if cfg.hf_repo:
                        from huggingface_hub import HfApi

                        api = HfApi()
                        api.create_repo(cfg.hf_repo, repo_type="model", private=True, exist_ok=True)
                        prefix = (cfg.hf_subdir or cfg.arm).strip("/")
                        for local_p in (best_path, metrics_path):
                            if local_p.exists():
                                api.upload_file(
                                    path_or_fileobj=str(local_p),
                                    path_in_repo=f"{prefix}/{local_p.name}",
                                    repo_id=cfg.hf_repo,
                                    repo_type="model",
                                )
                        print(f"[sys1:{cfg.arm}] synced best.pt@{global_step} -> {cfg.hf_repo}/{prefix}", flush=True)

            if cfg.save_every > 0 and global_step % cfg.save_every == 0:
                step_ckpt = save_training_checkpoint(
                    out_dir / f"step_{global_step:06d}.pt",
                    model=model,
                    optimizer=optimizer,
                    ema=ema,
                    cfg=cfg,
                    step=global_step,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    metrics=step_record,
                )
                latest_snap = out_dir / "latest.pt"
                shutil.copy2(step_ckpt, latest_snap)
                if cfg.hf_repo:
                    try:
                        from huggingface_hub import HfApi

                        api = HfApi()
                        api.create_repo(cfg.hf_repo, repo_type="model", private=True, exist_ok=True)
                        prefix = (cfg.hf_subdir or cfg.arm).strip("/")
                        for local_p in (latest_snap, metrics_path):
                            if local_p.exists():
                                api.upload_file(
                                    path_or_fileobj=str(local_p),
                                    path_in_repo=f"{prefix}/{local_p.name}",
                                    repo_id=cfg.hf_repo,
                                    repo_type="model",
                                )
                        print(f"[sys1:{cfg.arm}] synced latest.pt@{global_step} -> {cfg.hf_repo}/{prefix}", flush=True)
                    except (OSError, RuntimeError, ValueError) as exc:
                        print(f"[sys1:{cfg.arm}] warning: failed to sync latest.pt@{global_step}: {exc}", flush=True)

    # Flush any partial grad accumulation step if the dataset was smaller than grad_accum.
    if accum_count > 0 and global_step < target_steps:
        if cfg.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(model)
        global_step += 1

    latest_path = save_training_checkpoint(
        out_dir / "latest.pt",
        model=model,
        optimizer=optimizer,
        ema=ema,
        cfg=cfg,
        step=global_step,
        epoch=epoch,
        best_val_loss=best_val_loss,
        metrics=last_val_metrics or (history[-1] if history else {}),
    )
    best_path = out_dir / "best.pt"
    if not best_path.exists():
        save_training_checkpoint(
            best_path,
            model=model,
            optimizer=optimizer,
            ema=ema,
            cfg=cfg,
            step=global_step,
            epoch=epoch,
            best_val_loss=best_val_loss,
            metrics=last_val_metrics or (history[-1] if history else {}),
        )

    param_count = (
        int(model.count_parameters())
        if hasattr(model, "count_parameters")
        else sum(p.numel() for p in model.parameters())
    )
    summary = {
        "arm": cfg.arm,
        "steps": global_step,
        "epochs": epoch,
        "n_params": param_count,
        "train_rows": train_rows,
        "initial_loss": history[0]["loss"] if history else None,
        "final_loss": history[-1]["loss"] if history else None,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "val_metrics": last_val_metrics,
        "latest_checkpoint": str(latest_path),
        "best_checkpoint": str(best_path),
        "metrics_path": str(metrics_path),
        "history": history,
    }
    (out_dir / "summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or distill a Ponder System-1 model with NorMuonAdamW + EMA."
    )
    parser.add_argument("--arm", choices=_VALID_ARMS, default="fixed_gab")
    parser.add_argument("--train-shards", nargs="*", default=[])
    parser.add_argument("--val-parquet", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr-muon", type=float, default=0.02)
    parser.add_argument("--lr-adam", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--distill-temp", type=float, default=1.0)
    parser.add_argument("--wdl-loss-weight", type=float, default=0.25)
    parser.add_argument("--resign-loss-weight", type=float, default=0.20)
    parser.add_argument("--resign-pos-weight", type=float, default=1.0)
    parser.add_argument("--think-loss-weight", type=float, default=0.15)
    parser.add_argument("--think-teacher-weight", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-no-warmup", action="store_true")
    parser.add_argument("--freeze-resign-head", action="store_true")
    parser.add_argument("--select-metric", choices=("val_loss", "val_move_ce"), default="val_loss")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-month", default=CUTOFF_MONTH)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume-weights-only", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default="default",
    )
    parser.add_argument("--contiguous-ram", action="store_true")
    parser.add_argument("--train-cache", nargs="+", default=None)
    parser.add_argument("--val-cache", default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--hf-subdir", default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-loops", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--policy-head-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--min-muon-dim", type=int, default=64)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    train_cache: str | tuple[str, ...] | None = None
    if args.train_cache:
        train_cache = (
            args.train_cache[0]
            if len(args.train_cache) == 1
            else tuple(args.train_cache)
        )
    cfg = TrainSys1Config(
        arm=args.arm,
        train_shards=tuple(args.train_shards),
        val_parquet=args.val_parquet,
        out_dir=args.out_dir,
        steps=args.steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        grad_clip=args.grad_clip,
        distill_alpha=args.distill_alpha,
        distill_temp=args.distill_temp,
        wdl_loss_weight=args.wdl_loss_weight,
        resign_loss_weight=args.resign_loss_weight,
        resign_pos_weight=args.resign_pos_weight,
        think_loss_weight=args.think_loss_weight,
        think_teacher_weight=args.think_teacher_weight,
        ema_decay=args.ema_decay,
        ema_no_warmup=args.ema_no_warmup,
        freeze_resign_head=args.freeze_resign_head,
        select_metric=args.select_metric,
        bf16=args.bf16,
        fp16=args.fp16,
        fp8=args.fp8,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        max_train_month=args.max_train_month,
        val_every=args.val_every,
        save_every=args.save_every,
        log_every=args.log_every,
        resume=args.resume,
        resume_weights_only=args.resume_weights_only,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        contiguous_ram=args.contiguous_ram,
        train_cache=train_cache,
        val_cache=args.val_cache,
        hf_repo=args.hf_repo,
        hf_subdir=args.hf_subdir,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_loops=args.n_loops,
        d_ff=args.d_ff,
        policy_head_dim=args.policy_head_dim,
        dropout=args.dropout,
        min_muon_dim=args.min_muon_dim,
    )
    summary = train_sys1(cfg)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "history"},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
