from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.common import (
    default_device,
    gpu_info,
    install_model_deps,
    peak_vram_mb,
    read_hf_token,
    reset_peak_vram,
)
from ponder.eval.adapters.base import available_adapters, load_adapter
from ponder.eval.metrics import score_positions, summarize_scores
from ponder.schema import CUTOFF_MONTH, EvalPosition, Prediction, read_positions_parquet

PREDICTION_ARROW_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("ply", pa.int32()),
        ("target_move", pa.string()),
        ("target_prob", pa.float32()),
        ("target_rank", pa.int32()),
        ("nll", pa.float32()),
        ("hpd_mass", pa.float32()),
        ("top1_move", pa.string()),
        ("top1_prob", pa.float32()),
        ("top5_moves", pa.list_(pa.string())),
        ("top5_probs", pa.list_(pa.float32())),
        ("legal_moves", pa.list_(pa.string())),
        ("legal_probs", pa.list_(pa.float32())),
        ("wdl_win", pa.float32()),
        ("wdl_draw", pa.float32()),
        ("wdl_loss", pa.float32()),
        ("think_s", pa.float32()),
        ("resign_prob", pa.float32()),
    ]
)


def prediction_to_row(
    pos: EvalPosition,
    pred: Prediction,
    *,
    eps: float = 1e-12,
    max_legal_k: int | None = None,
) -> dict[str, Any]:
    """Serialize one (EvalPosition, Prediction) pair into the canonical predictions Parquet row."""
    ordered = sorted(pred.move_probs.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_move = ordered[0][0] if ordered else None
    top1_prob = float(ordered[0][1]) if ordered else None
    top5 = ordered[:5]
    top5_moves = [m for m, _ in top5]
    top5_probs = [float(p) for _, p in top5]

    kept = ordered if max_legal_k is None else ordered[:max_legal_k]
    legal_moves = [m for m, _ in kept]
    legal_probs = [float(p) for _, p in kept]

    target_prob: float | None = None
    target_rank: int | None = None
    nll: float | None = None
    hpd_mass: float | None = None
    if pos.target_move and ordered:
        t_prob = float(pred.move_probs.get(pos.target_move, 0.0))
        target_prob = t_prob
        nll = float(-math.log(max(t_prob, eps)))
        hpd_mass = float(sum(p for _, p in ordered if p > t_prob))
        rank = 1 + sum(1 for _, p in ordered if p > t_prob)
        target_rank = int(rank)

    wdl_w = None if pred.wdl is None else float(pred.wdl[0])
    wdl_d = None if pred.wdl is None else float(pred.wdl[1])
    wdl_l = None if pred.wdl is None else float(pred.wdl[2])

    return {
        "game_id": pos.game_id,
        "ply": int(pos.ply),
        "target_move": pos.target_move,
        "target_prob": target_prob,
        "target_rank": target_rank,
        "nll": nll,
        "hpd_mass": hpd_mass,
        "top1_move": top1_move,
        "top1_prob": top1_prob,
        "top5_moves": top5_moves,
        "top5_probs": top5_probs,
        "legal_moves": legal_moves,
        "legal_probs": legal_probs,
        "wdl_win": wdl_w,
        "wdl_draw": wdl_d,
        "wdl_loss": wdl_l,
        "think_s": None if pred.think_s is None else float(pred.think_s),
        "resign_prob": None if pred.resign_prob is None else float(pred.resign_prob),
    }


def write_predictions_parquet(
    positions: list[EvalPosition],
    predictions: list[Prediction],
    output_path: str | Path,
    *,
    max_legal_k: int | None = None,
) -> int:
    rows = [
        prediction_to_row(pos, pred, max_legal_k=max_legal_k)
        for pos, pred in zip(positions, predictions, strict=True)
    ]
    table = pa.Table.from_pylist(rows, schema=PREDICTION_ARROW_SCHEMA)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest, compression="zstd")
    return len(rows)


def _score_positions_batched(
    adapter: Any,
    positions: list[EvalPosition],
    *,
    batch_size: int,
    progress_every: int,
    use_game_grouping: bool,
) -> list[Prediction]:
    total = len(positions)
    t0 = time.perf_counter()
    preds: list[Prediction | None] = [None] * total
    done = 0
    next_log = progress_every

    if use_game_grouping:
        by_game: dict[str, list[int]] = {}
        for idx, pos in enumerate(positions):
            by_game.setdefault(pos.game_id, []).append(idx)
        for indices in by_game.values():
            game_pos = [positions[i] for i in indices]
            game_preds = adapter.score_game(game_pos)
            for idx, pred in zip(indices, game_preds, strict=True):
                preds[idx] = pred
            done += len(indices)
            if done >= next_log or done == total:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                vram = peak_vram_mb()
                vram_s = f", peak_vram_mb={vram:.1f}" if vram is not None else ""
                print(
                    f"[phase1_score] {done}/{total} ({done / elapsed:.1f} pos/s{vram_s})",
                    file=sys.stderr,
                    flush=True,
                )
                next_log = done + progress_every
    else:
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            chunk_preds = adapter.predict_batch(positions[start:end])
            for offset, pred in enumerate(chunk_preds):
                preds[start + offset] = pred
            done = end
            if done >= next_log or done == total:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                vram = peak_vram_mb()
                vram_s = f", peak_vram_mb={vram:.1f}" if vram is not None else ""
                print(
                    f"[phase1_score] {done}/{total} ({done / elapsed:.1f} pos/s{vram_s})",
                    file=sys.stderr,
                    flush=True,
                )
                next_log = done + progress_every

    return [p for p in preds if p is not None]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-score a Phase 1 EvalPosition Parquet file with a registered baseline adapter."
    )
    parser.add_argument("--model", required=True, choices=available_adapters())
    parser.add_argument("--input", required=True, type=Path, help="Input EvalPosition Parquet file")
    parser.add_argument("--output", required=True, type=Path, help="Output predictions Parquet file")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional path to write summary JSON")
    parser.add_argument("--device", default=None, help="Device string (default: cuda if available else cpu)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-legal-k", type=int, default=None, help="Optional cap on stored legal_moves/probs")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of positions scored")
    parser.add_argument(
        "--cutoff",
        default=CUTOFF_MONTH,
        help="Strict YYYY-MM cutoff enforced when reading input Parquet ('none' to disable)",
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--install-deps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calibration-path", type=Path, default=None, help="Optional Maia-3 calibration JSON")
    parser.add_argument("--engine-cmd", type=str, default=None, help="Optional UCI engine binary for Matilda")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path for ponder_sys1")
    parser.add_argument("--use-bf16", action="store_true", help="Enable bf16 autocast for ponder_sys1")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.install_deps:
        installed = install_model_deps(args.model)
        print(f"[phase1_score] installed deps for {args.model}: {installed}", file=sys.stderr, flush=True)

    device = args.device or default_device()
    hw = gpu_info()
    print(f"[phase1_score] hardware={json.dumps(hw)} device={device}", file=sys.stderr, flush=True)

    cutoff = None if str(args.cutoff).lower() == "none" else str(args.cutoff)
    positions = read_positions_parquet(args.input, cutoff=cutoff)
    if args.limit is not None:
        positions = positions[: args.limit]
    if not positions:
        raise ValueError(f"no positions loaded from {args.input}")

    hf_token = read_hf_token()
    adapter_kwargs: dict[str, Any] = {}
    if args.model.startswith(("allie_", "maia3_", "temporal_", "otter")) and hf_token is not None:
        adapter_kwargs["token"] = hf_token
    if args.model.startswith(("maia3_", "temporal_", "otter", "dsc_", "ponder_sys1")):
        adapter_kwargs["batch_size"] = args.batch_size
    if args.model.startswith("maia3_") and args.calibration_path is not None:
        adapter_kwargs["calibration_path"] = args.calibration_path
    if args.model == "matilda" and args.engine_cmd is not None:
        adapter_kwargs["engine_cmd"] = args.engine_cmd
    if args.model == "ponder_sys1":
        if args.checkpoint is not None:
            adapter_kwargs["checkpoint_path"] = args.checkpoint
        adapter_kwargs["use_bf16"] = args.use_bf16

    reset_peak_vram()
    t_load = time.perf_counter()
    adapter = load_adapter(args.model, device=device, **adapter_kwargs)
    load_s = time.perf_counter() - t_load

    use_game_grouping = args.model.startswith("allie_")
    t_score = time.perf_counter()
    try:
        predictions = _score_positions_batched(
            adapter,
            positions,
            batch_size=args.batch_size,
            progress_every=max(1, args.progress_every),
            use_game_grouping=use_game_grouping,
        )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()
    elapsed_s = time.perf_counter() - t_score
    vram_mb = peak_vram_mb()

    n_written = write_predictions_parquet(
        positions,
        predictions,
        args.output,
        max_legal_k=args.max_legal_k,
    )
    scores = score_positions(positions, predictions)
    eval_summary = summarize_scores(scores)

    summary = {
        "model": args.model,
        "adapter_name": adapter.name,
        "input": str(args.input),
        "output": str(args.output),
        "n_scored": n_written,
        "device": device,
        "gpu": hw,
        "load_s": round(load_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "positions_per_sec": round(n_written / max(elapsed_s, 1e-6), 2),
        "peak_vram_mb": vram_mb,
        "metrics": eval_summary.to_dict(),
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
