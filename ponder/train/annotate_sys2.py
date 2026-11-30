from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ponder.models.sys2.features import (
    CAND_FEAT_DIM,
    CTX_FEAT_DIM,
    HORIZONS,
    MAX_CANDIDATES,
    NUM_HORIZONS,
    MultiHorizonStockfish,
    Sys2Example,
    extract_candidate_features,
)
from ponder.schema import EvalPosition, Prediction, check_month

_SYS2_ARROW_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("ply", pa.int32()),
        ("fen", pa.string()),
        ("month", pa.string()),
        ("phase", pa.string()),
        ("self_elo", pa.int32()),
        ("opp_elo", pa.int32()),
        ("tc_base", pa.int32()),
        ("tc_inc", pa.int32()),
        ("speed", pa.string()),
        ("clock_band", pa.string()),
        ("think_band", pa.string()),
        ("under_30s", pa.bool_()),
        ("target_move", pa.string()),
        ("target_idx", pa.int32()),
        ("target_resign", pa.bool_()),
        ("target_wdl_outcome", pa.int8()),
        ("target_think_s", pa.float32()),
        ("white_player", pa.string()),
        ("black_player", pa.string()),
        ("max_candidates", pa.int32()),
        ("candidate_moves", pa.list_(pa.string())),
        ("cand_mask", pa.list_(pa.bool_())),
        ("prior_probs", pa.list_(pa.float32())),
        ("cand_feats", pa.list_(pa.float32())),
        ("ctx_feats", pa.list_(pa.float32())),
        ("move_classes", pa.list_(pa.string())),
        ("cpls", pa.list_(pa.float32())),
        ("blunder_types", pa.list_(pa.string())),
        ("pred_wdl", pa.list_(pa.float32())),
        ("pred_think_s", pa.float32()),
        ("pred_resign_prob", pa.float32()),
    ]
)


@dataclass(slots=True)
class Sys2Dataset:
    cand_feats: np.ndarray
    ctx_feats: np.ndarray
    cand_mask: np.ndarray
    prior_probs: np.ndarray
    target_idx: np.ndarray
    target_wdl_outcome: np.ndarray
    target_think_s: np.ndarray
    cpls: np.ndarray
    candidate_moves: list[tuple[str, ...]]
    move_classes: list[tuple[str, ...] | None]
    blunder_types: list[tuple[str, ...] | None]
    game_ids: list[str]
    plies: np.ndarray
    self_elos: np.ndarray
    opp_elos: np.ndarray
    speeds: list[str]
    clock_bands: list[str | None]
    think_bands: list[str | None]
    target_moves: list[str]
    white_players: list[str | None]
    black_players: list[str | None]
    metadata: list[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.game_ids)

    def __getitem__(self, idx: int) -> Sys2Example:
        has_labels = self.move_classes[idx] is not None
        return Sys2Example(
            candidate_moves=self.candidate_moves[idx],
            cand_mask=self.cand_mask[idx].copy(),
            prior_probs=self.prior_probs[idx].copy(),
            cand_feats=self.cand_feats[idx].copy(),
            ctx_feats=self.ctx_feats[idx].copy(),
            move_classes=self.move_classes[idx],
            cpls=self.cpls[idx].copy() if has_labels else None,
            blunder_types=self.blunder_types[idx],
            target_idx=int(self.target_idx[idx]),
        )

    def to_examples(self) -> list[Sys2Example]:
        return [self[i] for i in range(len(self))]


def parse_horizons(spec: str) -> tuple[int, ...]:
    cleaned = spec.strip().lower()
    if not cleaned or cleaned in {"none", "0"}:
        return ()
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    vals = tuple(int(p) for p in parts)
    if len(vals) > NUM_HORIZONS:
        raise ValueError(f"at most {NUM_HORIZONS} horizons are supported, got {vals!r}")
    if any(v < 1 for v in vals):
        raise ValueError(f"all horizons must be >= 1, got {vals!r}")
    if list(vals) != sorted(set(vals)):
        raise ValueError(f"horizons must be strictly increasing, got {vals!r}")
    return vals


def _resolve_feature_horizons(sf_horizons: tuple[int, ...]) -> tuple[int, ...]:
    # Preserve canonical HORIZONS slot positions when sf_horizons is a subset of HORIZONS.
    if not sf_horizons or set(sf_horizons).issubset(HORIZONS):
        return HORIZONS
    return sf_horizons


def load_predictions_parquet(path: str | Path) -> dict[tuple[str, int], Prediction]:
    table = pq.read_table(path)
    out: dict[tuple[str, int], Prediction] = {}
    for row in table.to_pylist():
        moves = row.get("legal_moves") or []
        probs = row.get("legal_probs") or []
        move_probs = {str(m): float(p) for m, p in zip(moves, probs, strict=True)}
        wdl = None
        if (
            row.get("wdl_win") is not None
            and row.get("wdl_draw") is not None
            and row.get("wdl_loss") is not None
        ):
            wdl = (float(row["wdl_win"]), float(row["wdl_draw"]), float(row["wdl_loss"]))
        think_s = None if row.get("think_s") is None else float(row["think_s"])
        resign_p = None if row.get("resign_prob") is None else float(row["resign_prob"])
        out[(str(row["game_id"]), int(row["ply"]))] = Prediction(
            move_probs=move_probs,
            wdl=wdl,
            think_s=think_s,
            resign_prob=resign_p,
        )
    return out


def load_eval_positions_with_players(
    path: str | Path,
    *,
    cutoff: str | None = None,
) -> list[tuple[EvalPosition, str | None, str | None]]:
    table = pq.read_table(path)
    cols = set(table.column_names)
    white_col = "white_player" if "white_player" in cols else ("white" if "white" in cols else None)
    black_col = "black_player" if "black_player" in cols else ("black" if "black" in cols else None)

    out: list[tuple[EvalPosition, str | None, str | None]] = []
    for row in table.to_pylist():
        check_month(str(row["month"]), cutoff)
        pos = EvalPosition.from_dict(row)
        wp = None if white_col is None or row.get(white_col) is None else str(row[white_col])
        bp = None if black_col is None or row.get(black_col) is None else str(row[black_col])
        out.append((pos, wp, bp))
    return out


def build_sys2_row(
    pos: EvalPosition,
    pred: Prediction,
    ex: Sys2Example,
    *,
    white_player: str | None = None,
    black_player: str | None = None,
) -> dict[str, Any]:
    k_dim = int(ex.cand_feats.shape[0])
    return {
        "game_id": pos.game_id,
        "ply": int(pos.ply),
        "fen": pos.fen,
        "month": pos.month,
        "phase": pos.phase,
        "self_elo": int(pos.self_elo),
        "opp_elo": int(pos.opp_elo),
        "tc_base": int(pos.tc_base),
        "tc_inc": int(pos.tc_inc),
        "speed": pos.speed,
        "clock_band": pos.clock_band,
        "think_band": pos.think_band,
        "under_30s": pos.under_30s,
        "target_move": pos.target_move,
        "target_idx": int(ex.target_idx),
        "target_resign": bool(pos.target_resign),
        "target_wdl_outcome": int(pos.mover_outcome),
        "target_think_s": pos.target_think_s,
        "white_player": white_player,
        "black_player": black_player,
        "max_candidates": k_dim,
        "candidate_moves": list(ex.candidate_moves),
        "cand_mask": [bool(v) for v in ex.cand_mask.tolist()],
        "prior_probs": [float(v) for v in ex.prior_probs.tolist()],
        "cand_feats": [float(v) for v in ex.cand_feats.reshape(-1).tolist()],
        "ctx_feats": [float(v) for v in ex.ctx_feats.tolist()],
        "move_classes": None if ex.move_classes is None else list(ex.move_classes),
        "cpls": None if ex.cpls is None else [float(v) for v in ex.cpls.tolist()],
        "blunder_types": None if ex.blunder_types is None else list(ex.blunder_types),
        "pred_wdl": None if pred.wdl is None else [float(x) for x in pred.wdl],
        "pred_think_s": pred.think_s,
        "pred_resign_prob": pred.resign_prob,
    }


def write_sys2_parquet(rows: Sequence[Mapping[str, Any]], path: str | Path) -> int:
    table = pa.Table.from_pylist(list(rows), schema=_SYS2_ARROW_SCHEMA)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest, compression="zstd")
    return len(rows)


def load_sys2_dataset(path: str | Path) -> Sys2Dataset:
    table = pq.read_table(path)
    rows = table.to_pylist()
    n = len(rows)

    if n == 0:
        k_dim = MAX_CANDIDATES
        return Sys2Dataset(
            cand_feats=np.zeros((0, k_dim, CAND_FEAT_DIM), dtype=np.float32),
            ctx_feats=np.zeros((0, CTX_FEAT_DIM), dtype=np.float32),
            cand_mask=np.zeros((0, k_dim), dtype=np.bool_),
            prior_probs=np.zeros((0, k_dim), dtype=np.float32),
            target_idx=np.zeros((0,), dtype=np.int64),
            target_wdl_outcome=np.zeros((0,), dtype=np.int8),
            target_think_s=np.zeros((0,), dtype=np.float32),
            cpls=np.zeros((0, k_dim), dtype=np.float32),
            candidate_moves=[],
            move_classes=[],
            blunder_types=[],
            game_ids=[],
            plies=np.zeros((0,), dtype=np.int32),
            self_elos=np.zeros((0,), dtype=np.int32),
            opp_elos=np.zeros((0,), dtype=np.int32),
            speeds=[],
            clock_bands=[],
            think_bands=[],
            target_moves=[],
            white_players=[],
            black_players=[],
            metadata=[],
        )

    k_dim = int(rows[0]["max_candidates"])
    cand_feats = np.empty((n, k_dim, CAND_FEAT_DIM), dtype=np.float32)
    ctx_feats = np.empty((n, CTX_FEAT_DIM), dtype=np.float32)
    cand_mask = np.empty((n, k_dim), dtype=np.bool_)
    prior_probs = np.empty((n, k_dim), dtype=np.float32)
    target_idx = np.empty((n,), dtype=np.int64)
    target_wdl_outcome = np.empty((n,), dtype=np.int8)
    target_think_s = np.full((n,), np.nan, dtype=np.float32)
    cpls = np.full((n, k_dim), np.nan, dtype=np.float32)

    candidate_moves: list[tuple[str, ...]] = []
    move_classes: list[tuple[str, ...] | None] = []
    blunder_types: list[tuple[str, ...] | None] = []
    game_ids: list[str] = []
    plies = np.empty((n,), dtype=np.int32)
    self_elos = np.empty((n,), dtype=np.int32)
    opp_elos = np.empty((n,), dtype=np.int32)
    speeds: list[str] = []
    clock_bands: list[str | None] = []
    think_bands: list[str | None] = []
    target_moves: list[str] = []
    white_players: list[str | None] = []
    black_players: list[str | None] = []
    metadata: list[dict[str, Any]] = []

    for i, row in enumerate(rows):
        row_k = int(row["max_candidates"])
        if row_k != k_dim:
            raise ValueError(f"inconsistent max_candidates at row {i}: {row_k} != {k_dim}")
        cf = np.asarray(row["cand_feats"], dtype=np.float32)
        if cf.size != k_dim * CAND_FEAT_DIM:
            raise ValueError(
                f"row {i} cand_feats length {cf.size} != {k_dim * CAND_FEAT_DIM}"
            )
        cand_feats[i] = cf.reshape(k_dim, CAND_FEAT_DIM)

        xf = np.asarray(row["ctx_feats"], dtype=np.float32)
        if xf.size != CTX_FEAT_DIM:
            raise ValueError(f"row {i} ctx_feats length {xf.size} != {CTX_FEAT_DIM}")
        ctx_feats[i] = xf

        cand_mask[i] = np.asarray(row["cand_mask"], dtype=np.bool_)
        prior_probs[i] = np.asarray(row["prior_probs"], dtype=np.float32)
        target_idx[i] = int(row["target_idx"])
        target_wdl_outcome[i] = int(row["target_wdl_outcome"])
        if row["target_think_s"] is not None:
            target_think_s[i] = float(row["target_think_s"])

        candidate_moves.append(tuple(row["candidate_moves"]))
        mc = row["move_classes"]
        move_classes.append(None if mc is None else tuple(mc))
        bt = row["blunder_types"]
        blunder_types.append(None if bt is None else tuple(bt))
        if row["cpls"] is not None:
            cpls[i] = np.asarray(row["cpls"], dtype=np.float32)

        gid = str(row["game_id"])
        ply = int(row["ply"])
        s_elo = int(row["self_elo"])
        o_elo = int(row["opp_elo"])
        spd = str(row["speed"])
        cb = row["clock_band"]
        tb = row["think_band"]
        tm = str(row["target_move"])
        wp = row.get("white_player")
        bp = row.get("black_player")

        game_ids.append(gid)
        plies[i] = ply
        self_elos[i] = s_elo
        opp_elos[i] = o_elo
        speeds.append(spd)
        clock_bands.append(cb)
        think_bands.append(tb)
        target_moves.append(tm)
        white_players.append(wp)
        black_players.append(bp)

        metadata.append(
            {
                "game_id": gid,
                "ply": ply,
                "fen": str(row["fen"]),
                "month": str(row["month"]),
                "phase": str(row["phase"]),
                "self_elo": s_elo,
                "opp_elo": o_elo,
                "tc_base": int(row["tc_base"]),
                "tc_inc": int(row["tc_inc"]),
                "speed": spd,
                "clock_band": cb,
                "think_band": tb,
                "under_30s": row["under_30s"],
                "target_move": tm,
                "target_idx": int(row["target_idx"]),
                "target_resign": bool(row["target_resign"]),
                "target_wdl_outcome": int(row["target_wdl_outcome"]),
                "target_think_s": row["target_think_s"],
                "white_player": wp,
                "black_player": bp,
                "pred_wdl": None if row["pred_wdl"] is None else tuple(float(x) for x in row["pred_wdl"]),
                "pred_think_s": row["pred_think_s"],
                "pred_resign_prob": row["pred_resign_prob"],
            }
        )

    return Sys2Dataset(
        cand_feats=cand_feats,
        ctx_feats=ctx_feats,
        cand_mask=cand_mask,
        prior_probs=prior_probs,
        target_idx=target_idx,
        target_wdl_outcome=target_wdl_outcome,
        target_think_s=target_think_s,
        cpls=cpls,
        candidate_moves=candidate_moves,
        move_classes=move_classes,
        blunder_types=blunder_types,
        game_ids=game_ids,
        plies=plies,
        self_elos=self_elos,
        opp_elos=opp_elos,
        speeds=speeds,
        clock_bands=clock_bands,
        think_bands=think_bands,
        target_moves=target_moves,
        white_players=white_players,
        black_players=black_players,
        metadata=metadata,
    )


def _annotate_chunk(
    items: list[tuple[int, EvalPosition, Prediction, str | None, str | None]],
    sf_path: str,
    sf_horizons: tuple[int, ...],
    feat_horizons: tuple[int, ...],
    max_candidates: int,
    hash_mb: int,
    classify_blunders: bool,
    blunder_reply_nodes: int,
) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    if not sf_horizons:
        for row_idx, pos, pred, wp, bp in items:
            ex = extract_candidate_features(
                pos,
                pred,
                sf_horizon_evals=None,
                max_candidates=max_candidates,
                horizons=feat_horizons,
            )
            out.append((row_idx, build_sys2_row(pos, pred, ex, white_player=wp, black_player=bp)))
        return out

    with MultiHorizonStockfish(
        sf_path,
        horizons=sf_horizons,
        threads=1,
        hash_mb=hash_mb,
    ) as sf:
        for row_idx, pos, pred, wp, bp in items:
            board = chess.Board(pos.fen)
            # Determine top-K candidate moves from System-1 prior before running Stockfish.
            if pred.move_probs and board.legal_moves.count() > 0:
                base_ex = extract_candidate_features(
                    pos,
                    pred,
                    sf_horizon_evals=None,
                    max_candidates=max_candidates,
                    horizons=feat_horizons,
                )
                cands = base_ex.candidate_moves
                sf_res = (
                    sf.evaluate(
                        board,
                        cands,
                        horizons=sf_horizons,
                        classify_blunders=classify_blunders,
                        blunder_reply_nodes=blunder_reply_nodes,
                    )
                    if cands
                    else None
                )
                ex = extract_candidate_features(
                    pos,
                    pred,
                    sf_horizon_evals=sf_res,
                    max_candidates=max_candidates,
                    horizons=feat_horizons,
                )
            else:
                ex = extract_candidate_features(
                    pos,
                    pred,
                    sf_horizon_evals=None,
                    max_candidates=max_candidates,
                    horizons=feat_horizons,
                )
            out.append((row_idx, build_sys2_row(pos, pred, ex, white_player=wp, black_player=bp)))
    return out


def annotate_sys2_dataset(
    eval_parquet: str | Path,
    preds_parquet: str | Path,
    out_parquet: str | Path,
    *,
    stockfish: str | Path = Path.home() / ".cache/ponder/stockfish19/stockfish",
    workers: int = 1,
    horizons: Sequence[int] = HORIZONS,
    limit: int | None = None,
    max_candidates: int = MAX_CANDIDATES,
    hash_mb: int = 32,
    classify_blunders: bool = True,
    blunder_reply_nodes: int = 15000,
    cutoff: str | None = None,
) -> int:
    sf_horizons = tuple(int(h) for h in horizons)
    if len(sf_horizons) > NUM_HORIZONS:
        raise ValueError(f"at most {NUM_HORIZONS} horizons are supported, got {sf_horizons!r}")
    if any(h < 1 for h in sf_horizons):
        raise ValueError(f"all horizons must be >= 1, got {sf_horizons!r}")
    if list(sf_horizons) != sorted(set(sf_horizons)):
        raise ValueError(f"horizons must be strictly increasing, got {sf_horizons!r}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")

    feat_horizons = _resolve_feature_horizons(sf_horizons)
    eval_rows = load_eval_positions_with_players(eval_parquet, cutoff=cutoff)
    pred_map = load_predictions_parquet(preds_parquet)

    items: list[tuple[int, EvalPosition, Prediction, str | None, str | None]] = []
    for pos, wp, bp in eval_rows:
        pred = pred_map.get((pos.game_id, pos.ply))
        if pred is None:
            continue
        items.append((len(items), pos, pred, wp, bp))
        if limit is not None and len(items) >= limit:
            break

    if not items:
        return write_sys2_parquet([], out_parquet)

    t0 = time.perf_counter()
    eff_workers = min(workers, len(items))
    chunks: list[list[tuple[int, EvalPosition, Prediction, str | None, str | None]]] = [
        [] for _ in range(eff_workers)
    ]
    for idx, item in enumerate(items):
        chunks[idx % eff_workers].append(item)

    indexed_rows: list[tuple[int, dict[str, Any]]] = []
    if eff_workers == 1:
        indexed_rows = _annotate_chunk(
            chunks[0],
            str(stockfish),
            sf_horizons,
            feat_horizons,
            max_candidates,
            hash_mb,
            classify_blunders,
            blunder_reply_nodes,
        )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=mp_ctx) as pool:
            futs = [
                pool.submit(
                    _annotate_chunk,
                    ch,
                    str(stockfish),
                    sf_horizons,
                    feat_horizons,
                    max_candidates,
                    hash_mb,
                    classify_blunders,
                    blunder_reply_nodes,
                )
                for ch in chunks
                if ch
            ]
            for fut in futs:
                indexed_rows.extend(fut.result())

    indexed_rows.sort(key=lambda pair: pair[0])
    rows = [row for _, row in indexed_rows]
    written = write_sys2_parquet(rows, out_parquet)
    dt = time.perf_counter() - t0
    print(
        f"[sys2] annotated {written} positions (horizons={sf_horizons}, workers={eff_workers}) "
        f"in {dt:.1f}s ({written / max(dt, 1e-6):.1f} pos/s) -> {out_parquet}",
        flush=True,
    )
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Annotate positions with System-1 priors and multi-horizon Stockfish features."
    )
    p.add_argument("--eval-parquet", type=Path, required=True)
    p.add_argument("--preds-parquet", type=Path, required=True)
    p.add_argument("--out-parquet", type=Path, required=True)
    p.add_argument(
        "--stockfish",
        type=Path,
        default=Path.home() / ".cache/ponder/stockfish19/stockfish",
    )
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument(
        "--horizons",
        type=str,
        default=",".join(str(h) for h in HORIZONS),
        help="Comma-separated Stockfish node horizons (or 'none' for 0-node features).",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    p.add_argument("--hash-mb", type=int, default=32)
    p.add_argument("--blunder-reply-nodes", type=int, default=15000)
    p.add_argument("--no-blunder-types", action="store_true")
    p.add_argument("--cutoff", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    horizons = parse_horizons(args.horizons)
    annotate_sys2_dataset(
        args.eval_parquet,
        args.preds_parquet,
        args.out_parquet,
        stockfish=args.stockfish,
        workers=args.workers,
        horizons=horizons,
        limit=args.limit,
        max_candidates=args.max_candidates,
        hash_mb=args.hash_mb,
        classify_blunders=not args.no_blunder_types,
        blunder_reply_nodes=args.blunder_reply_nodes,
        cutoff=args.cutoff,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
