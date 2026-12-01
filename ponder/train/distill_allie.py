from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Protocol, runtime_checkable

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ponder.data.bot_filter import LichessBotFilter
from ponder.eval.adapters.allie import (
    ALLIE_READ_SQUASH,
    ALLIE_VIEW_BLACK_ELO,
    ALLIE_VIEW_TC,
    ALLIE_VIEW_WHITE_ELO,
    HF_REPO,
    MAX_MOVES_PLIES,
    allie_calibration_beta,
    allie_kl_tilt,
    allie_log_odds_from_child_wdl,
    allie_resign_prob,
    prepare_allie_inputs,
)
from ponder.eval.adapters.base import (
    board_from_position,
    normalize_legal_probs,
    white_black_elos,
)
from ponder.schema import (
    CUTOFF_MONTH,
    EvalPosition,
    GameRecord,
    Prediction,
    clock_bucket,
    game_phase,
    outcome_for_mover,
    speed_bucket,
    think_bucket,
)

MAX_TEACHER_TOP_K = 16
DEFAULT_ALLIE_HEADER_LEN = 11
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

DISTILL_ARROW_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("month", pa.string()),
        ("ply", pa.int32()),
        ("fen", pa.string()),
        ("moves_prefix", pa.list_(pa.string())),
        ("clocks_prefix", pa.list_(pa.float32())),
        ("think_prefix", pa.list_(pa.float32())),
        ("target_move", pa.string()),
        ("target_think_s", pa.float32()),
        ("target_resign", pa.bool_()),
        ("mover_outcome", pa.int8()),
        ("self_elo", pa.int32()),
        ("opp_elo", pa.int32()),
        ("tc_base", pa.int32()),
        ("tc_inc", pa.int32()),
        ("self_clock_before", pa.float32()),
        ("opp_clock_before", pa.float32()),
        ("speed", pa.string()),
        ("clock_band", pa.string()),
        ("think_band", pa.string()),
        ("under_30s", pa.bool_()),
        ("phase", pa.string()),
        ("venue", pa.string()),
        ("is_verified_human", pa.bool_()),
        ("teacher_move_ucis", pa.list_(pa.string())),
        ("teacher_move_probs", pa.list_(pa.float32())),
        ("teacher_wdl", pa.list_(pa.float32())),
        ("teacher_think_s", pa.float32()),
        ("teacher_resign_prob", pa.float32()),
    ]
)


def check_pre_cutoff_month(month: str, max_month: str = CUTOFF_MONTH) -> None:
    """Enforce strict pre-cutoff filtering (month <= max_month) to prevent eval leakage."""
    if not _MONTH_RE.match(month):
        raise ValueError(f"invalid YYYY-MM month: {month!r}")
    if not _MONTH_RE.match(max_month):
        raise ValueError(f"invalid YYYY-MM max_month: {max_month!r}")
    if month > max_month:
        raise ValueError(
            f"month {month} exceeds pre-cutoff max_month {max_month}; refusing to include post-cutoff data"
        )


def read_hf_token() -> str | None:
    """Read HuggingFace token from env or ~/.cache/huggingface/token without logging it."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def canonicalize_teacher_moves(fen: str, move_ucis: Sequence[str]) -> list[int]:
    """Lazily map real-board UCI strings to System-1 canonical move indices when encoding exists."""
    from ponder.models.sys1.encoding import MOVE_TO_IDX, canonicalize_move

    board = chess.Board(fen)
    flip = board.turn == chess.BLACK
    out: list[int] = []
    for uci in move_ucis:
        canon = canonicalize_move(uci, flip)
        out.append(int(MOVE_TO_IDX[canon]))
    return out


def truncate_top_k_probs(
    move_probs: Mapping[str, float],
    *,
    board: chess.Board | None = None,
    top_k: int = MAX_TEACHER_TOP_K,
) -> tuple[list[str], list[float]]:
    """Return top-K (<= 16) legal UCI moves and float32 probs in descending order with sum <= 1.0."""
    if not (1 <= top_k <= MAX_TEACHER_TOP_K):
        raise ValueError(f"top_k must be in 1..={MAX_TEACHER_TOP_K}, got {top_k}")

    if board is not None:
        cleaned = normalize_legal_probs(board, move_probs)
    else:
        filtered: list[tuple[str, float]] = []
        total = 0.0
        for uci, raw_p in move_probs.items():
            val = float(raw_p)
            if not math.isfinite(val) or val < 0.0:
                val = 0.0
            filtered.append((str(uci), val))
            total += val
        if not filtered:
            return [], []
        if total > 1.0:
            filtered = [(u, p / total) for u, p in filtered]
        filtered.sort(key=lambda item: (-item[1], item[0]))
        cleaned = {u: p for u, p in filtered}

    if not cleaned:
        return [], []

    items = list(cleaned.items())[:top_k]
    ucis = [uci for uci, _ in items]
    probs_f32 = np.array([p for _, p in items], dtype=np.float32)

    # Guard against float32 rounding nudging the top-K sum slightly above 1.0.
    sum_f64 = float(np.sum(probs_f32, dtype=np.float64))
    if sum_f64 > 1.0:
        excess = sum_f64 - 1.0
        max_idx = int(np.argmax(probs_f32))
        adjusted = np.float32(max(0.0, float(probs_f32[max_idx]) - excess))
        while float(np.sum(probs_f32, dtype=np.float64)) - float(probs_f32[max_idx]) + float(adjusted) > 1.0:
            adjusted = np.nextafter(adjusted, np.float32(0.0))
        probs_f32[max_idx] = adjusted

    # Re-sort only if rounding adjustment swapped two nearly equal probabilities.
    order = sorted(range(len(ucis)), key=lambda i: (-float(probs_f32[i]), ucis[i]))
    ucis = [ucis[i] for i in order]
    probs = [float(probs_f32[i]) for i in order]
    return ucis, probs


def _normalize_wdl(wdl: tuple[float, float, float] | Sequence[float] | None) -> list[float] | None:
    if wdl is None:
        return None
    if len(wdl) != 3:
        raise ValueError(f"expected WDL of length 3, got {len(wdl)}")
    arr = np.array([float(x) for x in wdl], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite WDL values: {wdl!r}")
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if total <= 0.0:
        arr = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    else:
        arr /= total
    return [float(np.float32(x)) for x in arr]


def build_distill_row(
    pos: EvalPosition,
    pred: Prediction,
    *,
    top_k: int = MAX_TEACHER_TOP_K,
    max_month: str = CUTOFF_MONTH,
    pre_normalized: bool = False,
) -> dict[str, Any]:
    """Combine an EvalPosition and teacher Prediction into a Parquet-ready dict."""
    check_pre_cutoff_month(pos.month, max_month)
    board = None if pre_normalized else board_from_position(pos)
    ucis, probs = truncate_top_k_probs(pred.move_probs, board=board, top_k=top_k)
    wdl = _normalize_wdl(pred.wdl)
    think_s = None if pred.think_s is None else float(np.float32(pred.think_s))
    resign_p = None if pred.resign_prob is None else float(np.float32(min(max(pred.resign_prob, 0.0), 1.0)))

    row = pos.to_dict()
    row["teacher_move_ucis"] = ucis
    row["teacher_move_probs"] = probs
    row["teacher_wdl"] = wdl
    row["teacher_think_s"] = think_s
    row["teacher_resign_prob"] = resign_p
    return row


def write_distill_parquet(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    max_month: str = CUTOFF_MONTH,
) -> int:
    """Write distilled teacher rows to a zstd-compressed Parquet shard with pre-cutoff validation."""
    checked: list[dict[str, Any]] = []
    for row in rows:
        check_pre_cutoff_month(str(row["month"]), max_month)
        checked.append(dict(row))
    table = pa.Table.from_pylist(checked, schema=DISTILL_ARROW_SCHEMA)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest, compression="zstd")
    return len(checked)


def read_distill_parquet(
    path: str | Path,
    *,
    max_month: str | None = CUTOFF_MONTH,
) -> list[dict[str, Any]]:
    """Read a distilled teacher Parquet shard and optionally enforce the pre-cutoff month guard."""
    table = pq.read_table(path)
    rows = table.to_pylist()
    if max_month is not None:
        for row in rows:
            check_pre_cutoff_month(str(row["month"]), max_month)
    return rows


def iter_games_jsonl(
    path: str | Path,
    *,
    max_month: str = CUTOFF_MONTH,
) -> Iterator[GameRecord]:
    """Stream GameRecord rows from a .jsonl or .jsonl.gz file, enforcing pre-cutoff months."""
    src = Path(path)
    is_gzip = src.suffix == ".gz"
    if not is_gzip and src.is_file():
        with src.open("rb") as probe:
            is_gzip = probe.read(2) == b"\x1f\x8b"

    opener = gzip.open if is_gzip else open
    with opener(src, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            game = GameRecord.from_dict(json.loads(line))
            check_pre_cutoff_month(game.month, max_month)
            yield game


def load_pre_cutoff_positions_parquet(
    path: str | Path,
    *,
    max_month: str = CUTOFF_MONTH,
    require_verified_human: bool = True,
) -> tuple[list[EvalPosition], int]:
    """Load EvalPositions from Parquet, enforcing month <= max_month and optional human verification."""
    table = pq.read_table(path)
    positions: list[EvalPosition] = []
    skipped_unverified = 0
    for row in table.to_pylist():
        check_pre_cutoff_month(str(row["month"]), max_month)
        pos = EvalPosition.from_dict(row)
        if require_verified_human and not pos.is_verified_human:
            skipped_unverified += 1
            continue
        positions.append(pos)
    return positions, skipped_unverified


def _det_unit_float(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _ply_priority_score(
    *,
    phase: str,
    target_think_s: float | None,
    under_30s: bool | None,
    is_tactical: bool,
    jitter: float,
) -> float:
    score = 0.0
    if target_think_s is not None:
        if target_think_s > 7.0:
            score += 3.5
        elif target_think_s > 3.0:
            score += 2.0
    if under_30s:
        score += 2.5
    if phase == "endgame":
        score += 1.25
    if is_tactical:
        score += 0.75
    return score + 0.4 * jitter


def _select_balanced_plies(
    candidates: list[tuple[int, str, float]],
    plies_per_game: int,
) -> list[int]:
    """Select plies with balanced opening/middlegame/endgame coverage and high-signal priority."""
    if plies_per_game <= 0 or len(candidates) <= plies_per_game:
        return [ply for ply, _, _ in candidates]

    by_phase: dict[str, list[tuple[int, float]]] = {
        "opening": [],
        "middlegame": [],
        "endgame": [],
    }
    for ply, phase, score in candidates:
        by_phase[phase].append((ply, score))

    for phase in by_phase:
        by_phase[phase].sort(key=lambda pair: (-pair[1], pair[0]))

    present = [p for p in ("opening", "middlegame", "endgame") if by_phase[p]]
    phase_weights = {"opening": 0.20, "middlegame": 0.45, "endgame": 0.35}
    total_w = sum(phase_weights[p] for p in present)

    alloc: dict[str, int] = {p: 0 for p in present}
    # First guarantee at least one slot per present phase when budget allows.
    remaining = plies_per_game
    if remaining >= len(present):
        for p in present:
            alloc[p] = 1
            remaining -= 1

    # Distribute target share proportionally to phase weights, bounded by availability.
    for p in present:
        if remaining <= 0:
            break
        target_total = max(alloc[p], int(round(plies_per_game * (phase_weights[p] / total_w))))
        want = min(target_total, len(by_phase[p])) - alloc[p]
        if want > 0:
            take = min(want, remaining)
            alloc[p] += take
            remaining -= take

    chosen: set[int] = set()
    for p in present:
        for ply, _ in by_phase[p][: alloc[p]]:
            chosen.add(ply)

    if len(chosen) < plies_per_game:
        leftover = [(ply, score) for ply, _, score in candidates if ply not in chosen]
        leftover.sort(key=lambda pair: (-pair[1], pair[0]))
        for ply, _ in leftover[: plies_per_game - len(chosen)]:
            chosen.add(ply)

    return sorted(chosen)


def sample_game_positions(
    game: GameRecord,
    *,
    plies_per_game: int = 12,
    min_ply: int = 8,
    include_resign: bool = True,
    seed: int = 42,
    max_month: str = CUTOFF_MONTH,
) -> list[EvalPosition]:
    """Sample balanced high-signal plies plus optional terminal resignation position in one board pass."""
    check_pre_cutoff_month(game.month, max_month)
    if plies_per_game < 0:
        raise ValueError(f"plies_per_game must be >= 0, got {plies_per_game}")
    if min_ply < 0:
        raise ValueError(f"min_ply must be >= 0, got {min_ply}")

    n_moves = len(game.moves)
    if n_moves == 0:
        return []

    has_clocks = bool(game.clocks_after)
    thinks = game.think_times() if has_clocks else ()
    spd = speed_bucket(game.tc_base, game.tc_inc)
    usable_moves = min(n_moves, MAX_MOVES_PLIES)

    board = chess.Board()
    white_clk = float(game.tc_base) if has_clocks else 0.0
    black_clk = float(game.tc_base) if has_clocks else 0.0

    # Walk once so position construction is O(N) instead of re-playing prefixes per ply.
    snapshots: dict[int, EvalPosition] = {}
    candidates: list[tuple[int, str, float]] = []

    for ply in range(usable_moves):
        uci = game.moves[ply]
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal move {uci} at ply {ply} in game {game.game_id}")

        if ply >= min_ply:
            white_to_move = board.turn == chess.WHITE
            self_elo = game.white_elo if white_to_move else game.black_elo
            opp_elo = game.black_elo if white_to_move else game.white_elo
            if has_clocks:
                self_clk: float | None = white_clk if white_to_move else black_clk
                opp_clk: float | None = black_clk if white_to_move else white_clk
                clk_band: str | None = clock_bucket(self_clk, game.tc_base)
                under_30: bool | None = self_clk < 30.0
                target_think: float | None = thinks[ply]
                t_band: str | None = think_bucket(target_think)
            else:
                self_clk = None
                opp_clk = None
                clk_band = None
                under_30 = None
                target_think = None
                t_band = None

            phase = game_phase(board, ply)
            is_tactical = board.is_check() or board.is_capture(move) or move.promotion is not None
            jitter = _det_unit_float(seed, f"{game.game_id}:{ply}")
            score = _ply_priority_score(
                phase=phase,
                target_think_s=target_think,
                under_30s=under_30,
                is_tactical=is_tactical,
                jitter=jitter,
            )
            candidates.append((ply, phase, score))
            snapshots[ply] = EvalPosition(
                game_id=game.game_id,
                month=game.month,
                ply=ply,
                fen=board.fen(),
                moves_prefix=game.moves[:ply],
                clocks_prefix=game.clocks_after[:ply] if has_clocks else (),
                think_prefix=thinks[:ply] if has_clocks else (),
                target_move=uci,
                target_think_s=target_think,
                target_resign=False,
                mover_outcome=outcome_for_mover(game.result, white_to_move),
                self_elo=self_elo,
                opp_elo=opp_elo,
                tc_base=game.tc_base,
                tc_inc=game.tc_inc,
                self_clock_before=self_clk,
                opp_clock_before=opp_clk,
                speed=spd,
                clock_band=clk_band,
                think_band=t_band,
                under_30s=under_30,
                phase=phase,
                venue=game.venue,
                is_verified_human=game.is_verified_human,
            )

        board.push(move)
        if has_clocks:
            if ply % 2 == 0:
                white_clk = game.clocks_after[ply]
            else:
                black_clk = game.clocks_after[ply]

    selected_plies = _select_balanced_plies(candidates, plies_per_game)
    out = [snapshots[ply] for ply in selected_plies]

    if (
        include_resign
        and n_moves <= MAX_MOVES_PLIES
        and n_moves >= min_ply
        and game.termination == "normal"
        and game.result in ("1-0", "0-1")
        and not board.is_game_over(claim_draw=False)
    ):
        white_to_move = board.turn == chess.WHITE
        if outcome_for_mover(game.result, white_to_move) == -1:
            self_elo = game.white_elo if white_to_move else game.black_elo
            opp_elo = game.black_elo if white_to_move else game.white_elo
            if has_clocks:
                self_clk = white_clk if white_to_move else black_clk
                opp_clk = black_clk if white_to_move else white_clk
                clk_band = clock_bucket(self_clk, game.tc_base)
                under_30 = self_clk < 30.0
            else:
                self_clk = None
                opp_clk = None
                clk_band = None
                under_30 = None
            out.append(
                EvalPosition(
                    game_id=game.game_id,
                    month=game.month,
                    ply=n_moves,
                    fen=board.fen(),
                    moves_prefix=game.moves,
                    clocks_prefix=game.clocks_after if has_clocks else (),
                    think_prefix=thinks if has_clocks else (),
                    target_move="",
                    target_think_s=None,
                    target_resign=True,
                    mover_outcome=-1,
                    self_elo=self_elo,
                    opp_elo=opp_elo,
                    tc_base=game.tc_base,
                    tc_inc=game.tc_inc,
                    self_clock_before=self_clk,
                    opp_clock_before=opp_clk,
                    speed=spd,
                    clock_band=clk_band,
                    think_band=None,
                    under_30s=under_30,
                    phase=game_phase(board, n_moves),
                    venue=game.venue,
                    is_verified_human=game.is_verified_human,
                )
            )

    return out


@runtime_checkable
class TeacherProtocol(Protocol):
    name: str

    def score_game(self, positions: Sequence[EvalPosition]) -> list[Prediction]: ...


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "float"):
        val = val.float()
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy(), dtype=np.float64)
    return np.asarray(val, dtype=np.float64)


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(logits, 1.0 / len(logits), dtype=np.float64)
    return exps / denom


def _extract_field(obj: Any, names: Sequence[str]) -> tuple[str | None, Any]:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return name, obj[name]
        return None, None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return name, val
    return None, None


def _resolve_move_to_id(model: Any) -> dict[str, int] | None:
    move_to_id = getattr(model, "move_to_id", None)
    if isinstance(move_to_id, Mapping) and move_to_id:
        return {str(k): int(v) for k, v in move_to_id.items()}

    for attr in ("id_to_move", "move_vocab"):
        vocab = getattr(model, attr, None)
        if isinstance(vocab, Mapping) and vocab:
            return {str(v): int(k) for k, v in vocab.items()}
        if isinstance(vocab, (list, tuple)) and vocab:
            return {str(uci): idx for idx, uci in enumerate(vocab)}
    return None


def _resolve_forward_callable(model: Any) -> Any | None:
    inner = getattr(model, "model", None)
    if callable(inner):
        return inner
    fwd = getattr(model, "forward", None)
    if callable(fwd):
        return fwd
    return None


def _has_allie_step_prefill(model: Any) -> bool:
    allie_obj = getattr(model, "allie", None)
    inner = getattr(allie_obj, "model", None)
    if inner is None:
        return False
    mod = sys.modules.get(type(allie_obj).__module__)
    if mod is None:
        return False
    return (
        callable(getattr(mod, "step", None))
        and getattr(mod, "Cache", None) is not None
        and getattr(mod, "MOVE_ID", None) is not None
        and getattr(inner, "fast", None) is None
        and getattr(inner, "graphs", None) is None
    )


def _detect_allie_backend(model: Any, *, prefer_prefill: bool = True) -> str:
    if prefer_prefill:
        if _has_allie_step_prefill(model):
            return "allie_step_prefill"
        if callable(getattr(model, "analyze_game", None)):
            return "analyze_game_prefill"
        if (
            callable(getattr(model, "encode_game", None))
            and _resolve_forward_callable(model) is not None
            and _resolve_move_to_id(model) is not None
        ):
            return "forward_prefill"
    if callable(getattr(model, "analyze", None)):
        return "kv_analyze"
    raise TypeError(
        f"model {type(model).__name__} exposes neither allie_step_prefill, analyze_game, encode_game+forward+vocab, nor analyze"
    )


def _positions_share_single_trajectory(positions: Sequence[EvalPosition]) -> bool:
    if len(positions) <= 1:
        return True
    ordered = sorted(positions, key=lambda p: (p.ply, int(p.target_resign)))
    longest = ordered[-1]
    base_board = board_from_position(ordered[0])
    w0, b0 = white_black_elos(ordered[0], base_board.turn == chess.WHITE)
    tc0 = (ordered[0].tc_base, ordered[0].tc_inc)
    has_clocks0 = bool(ordered[0].clocks_prefix)

    for pos in ordered:
        if pos.game_id != longest.game_id:
            return False
        if (pos.tc_base, pos.tc_inc) != tc0:
            return False
        if longest.moves_prefix[: len(pos.moves_prefix)] != pos.moves_prefix:
            return False
        if bool(pos.clocks_prefix) != has_clocks0:
            return False
        if has_clocks0 and longest.clocks_prefix[: len(pos.clocks_prefix)] != pos.clocks_prefix:
            return False
        board = board_from_position(pos)
        w, b = white_black_elos(pos, board.turn == chess.WHITE)
        if (w, b) != (w0, b0):
            return False
    return True


class AllieFullGameTeacher:
    """Full-game Allie 2.1 teacher with automatic single-pass prefill and KV-cached analyze fallback."""

    def __init__(
        self,
        *,
        repo_id: str = HF_REPO,
        device: str = "cuda",
        dtype: str = "bfloat16",
        mode: str = "raw",
        prefer_prefill: bool = True,
        use_fast_prefill: bool = True,
        active_experts: int | None = None,
        int8: bool | None = None,
        backend: str | None = None,
        top_k_search: int = 12,
        token: str | None = None,
        model: Any | None = None,
    ) -> None:
        if mode not in ("raw", "calibrated"):
            raise ValueError(f"unsupported Allie teacher mode {mode!r}; expected 'raw' or 'calibrated'")
        if dtype not in ("bfloat16", "float32"):
            raise ValueError(f"unsupported dtype {dtype!r}; expected 'bfloat16' or 'float32'")

        self.repo_id = repo_id
        self.device = device
        self.dtype = dtype
        self.mode = mode
        self.prefer_prefill = bool(prefer_prefill)
        self.use_fast_prefill = bool(use_fast_prefill)
        self.active_experts = active_experts
        self.int8 = int8
        self.backend = backend
        self.top_k_search = int(top_k_search)
        self.token = token
        self._model = model
        self._resolved_backend: str | None = None
        self.name = f"allie_2_1_teacher_{mode}"

    @property
    def active_backend(self) -> str:
        model = self._ensure_model()
        if self._resolved_backend is None:
            self._resolved_backend = _detect_allie_backend(model, prefer_prefill=self.prefer_prefill)
        return self._resolved_backend

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from transformers import AutoModel

        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float32
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": self.device,
            "dtype": torch_dtype,
        }
        if self.active_experts is not None:
            kwargs["active_experts"] = self.active_experts
        if self.int8 is not None:
            kwargs["int8"] = self.int8
        if self.backend is not None:
            kwargs["backend"] = self.backend
        elif self.prefer_prefill:
            kwargs["backend"] = "torch"
        resolved_token = self.token if self.token is not None else read_hf_token()
        if resolved_token is not None:
            kwargs["token"] = resolved_token
        self._model = AutoModel.from_pretrained(self.repo_id, **kwargs)
        return self._model

    def _maybe_calibrate(
        self,
        model: Any,
        pos: EvalPosition,
        board: chess.Board,
        prior: dict[str, float],
        think_s: float | None,
    ) -> dict[str, float]:
        if self.mode != "calibrated" or len(prior) <= 1 or len(pos.moves_prefix) >= MAX_MOVES_PLIES:
            return prior
        beta = allie_calibration_beta(pos.self_elo, think_s, pos.speed)
        candidates = list(prior.keys())[: max(1, self.top_k_search)]
        child_values: dict[str, float] = {}
        for uci in candidates:
            child_board = board.copy(stack=False)
            child_board.push_uci(uci)
            if child_board.is_checkmate():
                child_values[uci] = float(math.atanh(ALLIE_READ_SQUASH))
            elif child_board.is_game_over():
                child_values[uci] = 0.0
            else:
                child_out = model.analyze(
                    moves=[*pos.moves_prefix, uci],
                    white_elo=ALLIE_VIEW_WHITE_ELO,
                    black_elo=ALLIE_VIEW_BLACK_ELO,
                    time_control=ALLIE_VIEW_TC,
                    clocks=None,
                )
                cw, cd, cl = (float(x) for x in child_out["wdl"])
                child_values[uci] = allie_log_odds_from_child_wdl((cw, cd, cl))
        tilted = allie_kl_tilt(prior, child_values, beta)
        return normalize_legal_probs(board, tilted)

    def _build_prediction(
        self,
        model: Any,
        pos: EvalPosition,
        board: chess.Board,
        raw_moves: Mapping[str, float],
        raw_wdl: Sequence[float],
        raw_think: float | None,
    ) -> Prediction:
        prior = normalize_legal_probs(board, raw_moves)
        w, d, loss = (float(x) for x in raw_wdl)
        wdl = (w, d, loss)
        think_s = None if raw_think is None else float(raw_think)
        resign_p = allie_resign_prob(
            wdl,
            pos.ply,
            pos.self_elo,
            pos.speed,
            pos.self_clock_before,
            pos.tc_base,
        )
        move_probs = self._maybe_calibrate(model, pos, board, prior, think_s)
        return Prediction(
            move_probs=move_probs,
            wdl=wdl,
            think_s=think_s,
            resign_prob=resign_p,
        )

    def _score_via_kv_analyze(self, model: Any, ordered_positions: list[EvalPosition]) -> list[Prediction]:
        preds: list[Prediction] = []
        for pos in ordered_positions:
            board = board_from_position(pos)
            if not any(board.legal_moves):
                preds.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            inp = prepare_allie_inputs(pos)
            out = model.analyze(
                moves=inp["moves"],
                white_elo=inp["white_elo"],
                black_elo=inp["black_elo"],
                time_control=inp["time_control"],
                clocks=inp["clocks"],
            )
            preds.append(
                self._build_prediction(
                    model,
                    pos,
                    board,
                    out["moves"],
                    out["wdl"],
                    out.get("think_time"),
                )
            )
        return preds

    def _score_via_analyze_game(self, model: Any, ordered_positions: list[EvalPosition]) -> list[Prediction]:
        longest = ordered_positions[-1]
        inp = prepare_allie_inputs(longest)
        plies = [len(p.moves_prefix) for p in ordered_positions]
        raw_outputs = model.analyze_game(
            moves=inp["moves"],
            plies=plies,
            white_elo=inp["white_elo"],
            black_elo=inp["black_elo"],
            time_control=inp["time_control"],
            clocks=inp["clocks"],
        )

        if isinstance(raw_outputs, Mapping):
            per_pos_outs = [raw_outputs[ply] for ply in plies]
        else:
            per_pos_outs = list(raw_outputs)
            if len(per_pos_outs) != len(ordered_positions):
                raise ValueError(
                    f"analyze_game returned {len(per_pos_outs)} outputs for {len(ordered_positions)} plies"
                )

        preds: list[Prediction] = []
        for pos, out in zip(ordered_positions, per_pos_outs, strict=True):
            board = board_from_position(pos)
            if not any(board.legal_moves):
                preds.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            preds.append(
                self._build_prediction(
                    model,
                    pos,
                    board,
                    out["moves"],
                    out["wdl"],
                    out.get("think_time"),
                )
            )
        return preds

    def _score_via_forward_prefill(self, model: Any, ordered_positions: list[EvalPosition]) -> list[Prediction]:
        longest = ordered_positions[-1]
        inp = prepare_allie_inputs(longest)
        move_to_id = _resolve_move_to_id(model)
        assert move_to_id is not None
        fwd = _resolve_forward_callable(model)
        assert fwd is not None

        encoded = model.encode_game(
            moves=inp["moves"],
            white_elo=inp["white_elo"],
            black_elo=inp["black_elo"],
            time_control=inp["time_control"],
            clocks=inp["clocks"],
        )

        header_len = int(
            getattr(
                model,
                "header_len",
                getattr(getattr(model, "config", None), "header_len", DEFAULT_ALLIE_HEADER_LEN),
            )
        )
        ply_indices_map: Mapping[int, int] | None = None
        if isinstance(encoded, Mapping):
            tokens = encoded.get("input_ids")
            if tokens is None:
                tokens = encoded.get("tokens")
            if tokens is None:
                raise ValueError("encode_game mapping must contain 'input_ids' or 'tokens'")
            if "header_len" in encoded:
                header_len = int(encoded["header_len"])
            if "ply_indices" in encoded and isinstance(encoded["ply_indices"], Mapping):
                ply_indices_map = encoded["ply_indices"]
        else:
            tokens = encoded

        sig = inspect.signature(fwd)
        params = sig.parameters
        call_kwargs: dict[str, Any] = {}
        call_args: tuple[Any, ...] = ()
        if "input_ids" in params:
            call_kwargs["input_ids"] = tokens
        elif "tokens" in params:
            call_kwargs["tokens"] = tokens
        else:
            call_args = (tokens,)

        if "torch" in sys.modules:
            import torch

            with torch.inference_mode():
                raw_out = fwd(*call_args, **call_kwargs)
        else:
            raw_out = fwd(*call_args, **call_kwargs)

        move_field, raw_move_logits = _extract_field(raw_out, ("move_logits", "policy_logits", "logits"))
        if raw_move_logits is None:
            raise ValueError(f"prefill forward output missing move logits (got {type(raw_out).__name__})")
        wdl_field, raw_wdl = _extract_field(raw_out, ("wdl_logits", "value_logits", "wdl"))
        _, raw_think = _extract_field(raw_out, ("think_time", "time_preds", "time"))

        move_arr = _to_numpy(raw_move_logits)
        if move_arr.ndim == 3:
            move_arr = move_arr[0]
        if move_arr.ndim != 2:
            raise ValueError(f"expected 2D or 3D move logits, got shape {move_arr.shape}")

        wdl_arr = None
        if raw_wdl is not None:
            wdl_arr = _to_numpy(raw_wdl)
            if wdl_arr.ndim == 3:
                wdl_arr = wdl_arr[0]

        think_arr = None
        if raw_think is not None:
            think_arr = _to_numpy(raw_think)
            if think_arr.ndim >= 2:
                think_arr = think_arr.reshape(-1)

        preds: list[Prediction] = []
        for pos in ordered_positions:
            board = board_from_position(pos)
            if not any(board.legal_moves):
                preds.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue

            ply_len = len(pos.moves_prefix)
            tok_idx = (
                int(ply_indices_map[ply_len])
                if ply_indices_map is not None and ply_len in ply_indices_map
                else header_len + ply_len - 1
            )
            if not (0 <= tok_idx < move_arr.shape[0]):
                raise IndexError(
                    f"token index {tok_idx} out of bounds for sequence length {move_arr.shape[0]} at ply {ply_len}"
                )

            step_logits = move_arr[tok_idx]
            legal_ucis = sorted(mv.uci() for mv in board.legal_moves)
            valid_ucis: list[str] = []
            valid_logits: list[float] = []
            for uci in legal_ucis:
                vid = move_to_id.get(uci)
                if vid is not None and 0 <= vid < step_logits.shape[0]:
                    valid_ucis.append(uci)
                    valid_logits.append(float(step_logits[vid]))

            if valid_ucis:
                probs_vec = _stable_softmax(np.asarray(valid_logits, dtype=np.float64))
                raw_probs = {u: float(p) for u, p in zip(valid_ucis, probs_vec, strict=True)}
            else:
                raw_probs = {}

            if wdl_arr is not None:
                step_wdl = wdl_arr[tok_idx]
                is_logits = (
                    (wdl_field is not None and "logit" in wdl_field)
                    or bool(np.any(step_wdl < 0.0))
                    or not math.isclose(float(np.sum(step_wdl)), 1.0, abs_tol=1e-2)
                )
                wdl_vec = _stable_softmax(step_wdl) if is_logits else step_wdl
                wdl_tuple = (float(wdl_vec[0]), float(wdl_vec[1]), float(wdl_vec[2]))
            else:
                wdl_tuple = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

            think_val: float | None = None
            if think_arr is not None and ply_len >= 2 and tok_idx < think_arr.shape[0]:
                v = float(think_arr[tok_idx])
                if math.isfinite(v) and v >= 0.0:
                    think_val = v

            preds.append(
                self._build_prediction(
                    model,
                    pos,
                    board,
                    raw_probs,
                    wdl_tuple,
                    think_val,
                )
            )
        return preds

    def _prepare_allie_step_batch(
        self,
        mod: Any,
        games_ordered: Sequence[Sequence[EvalPosition]],
    ) -> dict[str, Any]:
        """Prepare CPU tensors and legal-move tables for a batch of full games."""
        import torch

        move_id = mod.MOVE_ID
        hdr = int(mod.HEADER)
        need_board_copy = self.mode == "calibrated"

        ids_list: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        feats_list: list[torch.Tensor] = []
        boards_list: list[torch.Tensor] = []
        lengths: list[int] = []
        game_starts: list[int] = []
        needed_tok_indices: list[int] = []
        game_entries: list[list[tuple[EvalPosition, list[str] | None, list[int] | None, chess.Board | None]]] = []

        cursor = 0
        for ordered_positions in games_ordered:
            longest = ordered_positions[-1]
            inp = prepare_allie_inputs(longest)
            ucis = inp["moves"]
            base, inc = inp["time_control"] if inp["time_control"] is not None else (None, None)
            raw_clocks = inp["clocks"]
            if raw_clocks is not None:
                known = base if (any(c is not None for c in raw_clocks) or not ucis) else None
                clocks = mod.fill(list(raw_clocks), known)
            else:
                known = None
                clocks = mod.fill([None] * len(ucis), None)

            tokens = mod.header(base, inc, inp["white_elo"], inp["black_elo"]) + [
                move_id[m] for m in ucis
            ]
            seq_len = len(tokens)
            feats = [
                mod.features(p - hdr + 1, known, inc, clocks) if p >= hdr - 1 else [-1] * 3
                for p in range(seq_len)
            ]
            boards = [mod.START]
            while len(boards) < seq_len:
                p = len(boards)
                boards.append(mod.advance(boards[-1], tokens[p]) if p >= hdr else mod.START)
            b_arr = np.frombuffer(b"".join(boards), np.uint8).reshape(seq_len, 68).copy()

            ids_list.append(torch.tensor(tokens, dtype=torch.long))
            pos_list.append(torch.arange(seq_len, dtype=torch.long))
            feats_list.append(torch.tensor(feats, dtype=torch.float32))
            boards_list.append(torch.from_numpy(b_arr))
            lengths.append(seq_len)
            game_starts.append(cursor)

            # Single-pass board replay across all sampled plies in this game.
            board = chess.Board()
            cur_ply = 0
            entries: list[tuple[EvalPosition, list[str] | None, list[int] | None, chess.Board | None]] = []
            for pos in ordered_positions:
                target_ply = len(pos.moves_prefix)
                if target_ply == 0 and cur_ply == 0 and pos.fen != chess.STARTING_FEN:
                    pos_board = board_from_position(pos)
                else:
                    while cur_ply < target_ply:
                        board.push_uci(longest.moves_prefix[cur_ply])
                        cur_ply += 1
                    pos_board = board
                legal = [mv.uci() for mv in pos_board.legal_moves]
                if not legal:
                    entries.append((pos, None, None, None))
                else:
                    legal_ids = [move_id[m] for m in legal]
                    needed_tok_indices.append(cursor + hdr - 1 + target_ply)
                    entries.append(
                        (pos, legal, legal_ids, pos_board.copy(stack=False) if need_board_copy else None)
                    )
            game_entries.append(entries)
            cursor += seq_len

        return {
            "ids_list": ids_list,
            "pos_list": pos_list,
            "feats_list": feats_list,
            "boards_list": boards_list,
            "lengths": lengths,
            "game_starts": game_starts,
            "needed_tok_indices": needed_tok_indices,
            "game_entries": game_entries,
        }

    def _forward_allie_prepared(
        self,
        model: Any,
        mod: Any,
        prepared: dict[str, Any],
    ) -> Any:
        """Run zero-KV-cache batched FlashAttention prefill (or reference mod.step fallback)."""
        import torch
        from torch.nn import functional as F

        needed_tok_indices: list[int] = prepared["needed_tok_indices"]
        if not needed_tok_indices:
            return None

        inner = model.allie.model
        use_fast = (
            self.use_fast_prefill
            and callable(getattr(inner, "forward", None))
            and hasattr(inner, "scale")
            and hasattr(inner, "device")
            and hasattr(inner, "dtype")
        )
        if not use_fast:
            items = [
                (mod.Cache(inner, capacity=max(128, length)), ids_t, feats_t, boards_t)
                for length, ids_t, feats_t, boards_t in zip(
                    prepared["lengths"],
                    prepared["ids_list"],
                    prepared["feats_list"],
                    prepared["boards_list"],
                    strict=True,
                )
            ]
            logits_all = mod.step(inner, items, every=True)
            idx_t = torch.tensor(needed_tok_indices, dtype=torch.long, device=logits_all.device)
            return logits_all.index_select(0, idx_t)

        dev = inner.device
        lengths: list[int] = prepared["lengths"]
        num_games = len(lengths)
        t_max = max(lengths)

        ids_d = torch.cat(prepared["ids_list"]).to(dev, non_blocking=True)
        pos_d = torch.cat(prepared["pos_list"]).to(dev, non_blocking=True)
        feats_d = torch.cat(prepared["feats_list"]).to(dev, non_blocking=True)
        boards_d = torch.cat(prepared["boards_list"]).to(dev, non_blocking=True)
        starts_d = torch.tensor(prepared["game_starts"], dtype=torch.long, device=dev)
        last_d = torch.tensor(needed_tok_indices, dtype=torch.long, device=dev)

        pad_idx_d: torch.Tensor | None = None
        if num_games > 1:
            pad_idx_d = torch.cat(
                [torch.arange(g * t_max, g * t_max + length, dtype=torch.long) for g, length in enumerate(lengths)]
            ).to(dev, non_blocking=True)

        pad_bufs: list[torch.Tensor] | None = None

        def previous(e: torch.Tensor) -> torch.Tensor:
            p = torch.empty_like(e)
            if e.size(0) > 1:
                p[1:] = e[:-1]
            p[starts_d] = 0
            return p

        def attend(_layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            nonlocal pad_bufs
            if num_games == 1:
                return (
                    F.scaled_dot_product_attention(
                        q.transpose(0, 1).unsqueeze(0),
                        k.transpose(0, 1).unsqueeze(0),
                        v.transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        scale=inner.scale,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                )
            assert pad_idx_d is not None
            heads, hd = q.shape[1], q.shape[2]
            if pad_bufs is None:
                # Zero-initialized right-padding guarantees masked slots never carry NaNs.
                pad_bufs = [
                    torch.zeros((num_games, t_max, heads, hd), dtype=q.dtype, device=q.device),
                    torch.zeros((num_games, t_max, heads, hd), dtype=k.dtype, device=k.device),
                    torch.zeros((num_games, t_max, heads, hd), dtype=v.dtype, device=v.device),
                ]
            q_pad, k_pad, v_pad = pad_bufs
            q_pad.view(-1, heads, hd).index_copy_(0, pad_idx_d, q)
            k_pad.view(-1, heads, hd).index_copy_(0, pad_idx_d, k)
            v_pad.view(-1, heads, hd).index_copy_(0, pad_idx_d, v)
            y_pad = (
                F.scaled_dot_product_attention(
                    q_pad.transpose(1, 2),
                    k_pad.transpose(1, 2),
                    v_pad.transpose(1, 2),
                    is_causal=True,
                    scale=inner.scale,
                )
                .transpose(1, 2)
                .contiguous()
            )
            return y_pad.view(-1, heads, hd).index_select(0, pad_idx_d)

        with torch.inference_mode():
            return inner.forward(ids_d, pos_d, feats_d, boards_d, previous, attend, last=last_d)

    def _decode_allie_prepared(
        self,
        model: Any,
        mod: Any,
        prepared: dict[str, Any],
        logits_needed: Any,
    ) -> list[list[Prediction]]:
        """Vectorized WDL/think decoding plus single-pass legal move softmax."""
        import torch

        game_entries = prepared["game_entries"]
        if logits_needed is None:
            return [
                [Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None) for _ in entries]
                for entries in game_entries
            ]

        time_slice = mod.TIME
        wdl_slice = mod.WDL
        centres = np.asarray(mod.CENTRES, dtype=np.float64)

        with torch.inference_mode():
            wdl_np = torch.softmax(logits_needed[:, wdl_slice].double(), dim=-1).cpu().numpy()
            time_probs_np = torch.softmax(logits_needed[:, time_slice].double(), dim=-1).cpu().numpy()
            think_np = time_probs_np @ centres
            logits_cpu = logits_needed.float().cpu().numpy()

        batch_out: list[list[Prediction]] = []
        row_idx = 0
        raw_mode = self.mode == "raw"
        for entries in game_entries:
            game_preds: list[Prediction] = []
            for pos, legal, legal_ids, board_copy in entries:
                if legal is None or legal_ids is None:
                    game_preds.append(
                        Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None)
                    )
                    continue
                z_legal = logits_cpu[row_idx, legal_ids].astype(np.float64, copy=False)
                probs = _stable_softmax(z_legal)
                order = sorted(range(len(legal)), key=lambda i: (-float(probs[i]), legal[i]))
                prior = {legal[i]: float(probs[i]) for i in order}

                w_row = wdl_np[row_idx]
                wdl = (float(w_row[0]), float(w_row[1]), float(w_row[2]))
                think_s = float(think_np[row_idx]) if len(pos.moves_prefix) >= 2 else None
                row_idx += 1

                if raw_mode:
                    resign_p = allie_resign_prob(
                        wdl,
                        pos.ply,
                        pos.self_elo,
                        pos.speed,
                        pos.self_clock_before,
                        pos.tc_base,
                    )
                    game_preds.append(
                        Prediction(
                            move_probs=prior,
                            wdl=wdl,
                            think_s=think_s,
                            resign_prob=resign_p,
                        )
                    )
                else:
                    assert board_copy is not None
                    game_preds.append(self._build_prediction(model, pos, board_copy, prior, wdl, think_s))
            batch_out.append(game_preds)
        return batch_out

    def _score_via_allie_step_batch(
        self,
        model: Any,
        games_ordered: Sequence[Sequence[EvalPosition]],
    ) -> list[list[Prediction]]:
        """Score a batch of full games in ONE GPU forward pass."""
        mod = sys.modules[type(model.allie).__module__]
        prepared = self._prepare_allie_step_batch(mod, games_ordered)
        logits_needed = self._forward_allie_prepared(model, mod, prepared)
        return self._decode_allie_prepared(model, mod, prepared, logits_needed)

    def _validate_and_order_batch(
        self,
        games_positions: Sequence[Sequence[EvalPosition]],
    ) -> tuple[bool, list[list[int]], list[list[EvalPosition]]]:
        orders: list[list[int]] = []
        ordered_games: list[list[EvalPosition]] = []
        for positions in games_positions:
            if not positions:
                orders.append([])
                ordered_games.append([])
                continue
            for pos in positions:
                if len(pos.moves_prefix) > MAX_MOVES_PLIES:
                    raise ValueError(
                        f"Allie context supports at most {MAX_MOVES_PLIES} plies, got {len(pos.moves_prefix)}"
                    )
            order = sorted(range(len(positions)), key=lambda i: (positions[i].ply, int(positions[i].target_resign)))
            ord_pos = [positions[i] for i in order]
            if not _positions_share_single_trajectory(ord_pos):
                return False, [], []
            orders.append(order)
            ordered_games.append(ord_pos)
        return True, orders, ordered_games

    @staticmethod
    def _restore_batch_order(
        num_games: int,
        non_empty_idx: list[int],
        orders: list[list[int]],
        batched_preds: list[list[Prediction]],
    ) -> list[list[Prediction]]:
        results: list[list[Prediction]] = [[] for _ in range(num_games)]
        for slot, ord_preds in zip(non_empty_idx, batched_preds, strict=True):
            order = orders[slot]
            restored: list[Prediction | None] = [None] * len(order)
            for orig_idx, pred in zip(order, ord_preds, strict=True):
                restored[orig_idx] = pred
            results[slot] = [p for p in restored if p is not None]
        return results

    def score_games_batched(
        self,
        games_positions: Sequence[Sequence[EvalPosition]],
    ) -> list[list[Prediction]]:
        """Score multiple games in a single batched GPU forward pass when supported."""
        if not games_positions:
            return []
        model = self._ensure_model()
        backend = self.active_backend
        if backend != "allie_step_prefill":
            return [self.score_game(gp) for gp in games_positions]

        can_batch, orders, ordered_games = self._validate_and_order_batch(games_positions)
        if not can_batch:
            return [self.score_game(gp) for gp in games_positions]

        non_empty_idx = [i for i, g in enumerate(ordered_games) if g]
        non_empty_games = [ordered_games[i] for i in non_empty_idx]
        batched_preds = self._score_via_allie_step_batch(model, non_empty_games) if non_empty_games else []
        return self._restore_batch_order(len(games_positions), non_empty_idx, orders, batched_preds)

    def score_game_chunks_pipelined(
        self,
        chunks: Sequence[Sequence[Sequence[EvalPosition]]],
    ) -> list[list[list[Prediction]]]:
        """Score multiple game batches, overlapping CPU prep of batch k+1 with GPU forward of batch k."""
        if not chunks:
            return []
        model = self._ensure_model()
        if self.active_backend != "allie_step_prefill" or len(chunks) == 1:
            return [self.score_games_batched(chunk) for chunk in chunks]

        from concurrent.futures import ThreadPoolExecutor

        mod = sys.modules[type(model.allie).__module__]
        meta_list: list[tuple[bool, int, list[int], list[list[int]], list[list[EvalPosition]]]] = []
        for chunk in chunks:
            can_batch, orders, ordered_games = self._validate_and_order_batch(chunk)
            if not can_batch:
                meta_list.append((False, len(chunk), [], [], []))
                continue
            non_empty_idx = [i for i, g in enumerate(ordered_games) if g]
            non_empty_games = [ordered_games[i] for i in non_empty_idx]
            meta_list.append((True, len(chunk), non_empty_idx, orders, non_empty_games))

        out: list[list[list[Prediction]]] = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            def _submit_prep(ci: int):
                ok, _n, _ne, _ord, neg = meta_list[ci]
                if not ok or not neg:
                    return None
                return pool.submit(self._prepare_allie_step_batch, mod, neg)

            next_fut = _submit_prep(0)
            for ci, chunk in enumerate(chunks):
                cur_fut = next_fut
                next_fut = _submit_prep(ci + 1) if (ci + 1) < len(chunks) else None
                ok, n_games, non_empty_idx, orders, non_empty_games = meta_list[ci]
                if not ok:
                    out.append([self.score_game(gp) for gp in chunk])
                    continue
                if not non_empty_games:
                    out.append([[] for _ in range(n_games)])
                    continue
                assert cur_fut is not None
                prepared = cur_fut.result()
                logits_needed = self._forward_allie_prepared(model, mod, prepared)
                batched_preds = self._decode_allie_prepared(model, mod, prepared, logits_needed)
                out.append(self._restore_batch_order(n_games, non_empty_idx, orders, batched_preds))
        return out

    def score_game(self, positions: Sequence[EvalPosition]) -> list[Prediction]:
        """Score all positions from one game in ascending ply order using prefill or KV reuse."""
        if not positions:
            return []
        for pos in positions:
            if len(pos.moves_prefix) > MAX_MOVES_PLIES:
                raise ValueError(
                    f"Allie context supports at most {MAX_MOVES_PLIES} plies, got {len(pos.moves_prefix)}"
                )

        model = self._ensure_model()
        backend = self.active_backend
        order = sorted(range(len(positions)), key=lambda i: (positions[i].ply, int(positions[i].target_resign)))
        ordered_positions = [positions[i] for i in order]

        can_prefill = _positions_share_single_trajectory(ordered_positions)
        if backend == "allie_step_prefill" and can_prefill:
            ordered_preds = self._score_via_allie_step_batch(model, [ordered_positions])[0]
        elif backend == "analyze_game_prefill" and can_prefill:
            ordered_preds = self._score_via_analyze_game(model, ordered_positions)
        elif backend == "forward_prefill" and can_prefill:
            ordered_preds = self._score_via_forward_prefill(model, ordered_positions)
        else:
            ordered_preds = self._score_via_kv_analyze(model, ordered_positions)

        restored: list[Prediction | None] = [None] * len(positions)
        for orig_idx, pred in zip(order, ordered_preds, strict=True):
            restored[orig_idx] = pred
        return [p for p in restored if p is not None]


def _score_bucketed_super_batch(
    teacher: TeacherProtocol,
    pending: Sequence[list[EvalPosition]],
    batch_games: int,
) -> list[list[Prediction]]:
    """Length-sort games into tight batches for minimal attention padding, restoring input order."""
    n = len(pending)
    if n == 0:
        return []
    step_sz = max(1, int(batch_games))
    has_pipe = callable(getattr(teacher, "score_game_chunks_pipelined", None))
    has_batch = callable(getattr(teacher, "score_games_batched", None))
    if not (has_pipe or has_batch) or n == 1:
        return [teacher.score_game(gp) for gp in pending]

    order = sorted(range(n), key=lambda i: max((len(p.moves_prefix) for p in pending[i]), default=0))
    chunks: list[list[list[EvalPosition]]] = []
    chunk_indices: list[list[int]] = []
    for start in range(0, n, step_sz):
        idxs = order[start : start + step_sz]
        chunk_indices.append(idxs)
        chunks.append([pending[i] for i in idxs])

    if has_pipe:
        chunk_results = teacher.score_game_chunks_pipelined(chunks)  # type: ignore[attr-defined]
    else:
        chunk_results = [
            teacher.score_games_batched(ch) if len(ch) > 1 else [teacher.score_game(ch[0])]  # type: ignore[attr-defined]
            for ch in chunks
        ]

    restored: list[list[Prediction] | None] = [None] * n
    for idxs, preds_list in zip(chunk_indices, chunk_results, strict=True):
        for orig_i, preds in zip(idxs, preds_list, strict=True):
            restored[orig_i] = preds
    return [p if p is not None else [] for p in restored]


def distill_positions(
    positions: Sequence[EvalPosition],
    teacher: TeacherProtocol,
    *,
    top_k: int = MAX_TEACHER_TOP_K,
    max_month: str = CUTOFF_MONTH,
    progress_every: int = 500,
    batch_games: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Group positions by game_id, score games in batches using full-game prefill, and emit Parquet-ready rows."""
    for pos in positions:
        check_pre_cutoff_month(pos.month, max_month)

    by_game: dict[str, list[int]] = {}
    for idx, pos in enumerate(positions):
        by_game.setdefault(pos.game_id, []).append(idx)

    rows: list[dict[str, Any] | None] = [None] * len(positions)
    scored = 0
    t0 = time.perf_counter()
    game_groups = list(by_game.values())
    step_sz = max(1, int(batch_games))
    super_sz = max(step_sz, step_sz * 4)
    pre_norm = isinstance(teacher, AllieFullGameTeacher)

    for start in range(0, len(game_groups), super_sz):
        chunk_groups = game_groups[start : start + super_sz]
        chunk_positions = [[positions[i] for i in grp] for grp in chunk_groups]
        chunk_preds = _score_bucketed_super_batch(teacher, chunk_positions, step_sz)

        for grp, gp, preds in zip(chunk_groups, chunk_positions, chunk_preds, strict=True):
            if len(preds) != len(gp):
                raise RuntimeError(f"teacher returned {len(preds)} predictions for {len(gp)} positions")
            for orig_idx, pos, pred in zip(grp, gp, preds, strict=True):
                rows[orig_idx] = build_distill_row(
                    pos, pred, top_k=top_k, max_month=max_month, pre_normalized=pre_norm
                )
                scored += 1
                if progress_every > 0 and scored % progress_every == 0:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    print(
                        f"[distill] {scored}/{len(positions)} positions ({scored / dt:.1f} pos/s)",
                        flush=True,
                    )

    elapsed = max(time.perf_counter() - t0, 1e-6)
    final_rows = [r for r in rows if r is not None]
    stats = _summarize_distill_rows(
        final_rows,
        teacher_name=teacher.name,
        games_count=len(by_game),
        elapsed_s=elapsed,
        top_k=top_k,
        max_month=max_month,
    )
    return final_rows, stats


def distill_games(
    games: Iterable[GameRecord],
    teacher: TeacherProtocol,
    *,
    plies_per_game: int = 12,
    min_ply: int = 8,
    include_resign: bool = True,
    top_k: int = MAX_TEACHER_TOP_K,
    max_month: str = CUTOFF_MONTH,
    seed: int = 42,
    limit: int | None = None,
    progress_every: int = 500,
    require_verified_human: bool = True,
    batch_games: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample plies per game and run batched full-game teacher distillation."""
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")

    rows: list[dict[str, Any]] = []
    games_processed = 0
    games_skipped_unverified = 0
    t0 = time.perf_counter()
    step_sz = max(1, int(batch_games))
    super_sz = max(step_sz, step_sz * 4)
    pre_norm = isinstance(teacher, AllieFullGameTeacher)
    pending: list[list[EvalPosition]] = []
    pending_count = 0

    def _flush() -> None:
        nonlocal games_processed, pending, pending_count
        if not pending:
            return
        batch_preds = _score_bucketed_super_batch(teacher, pending, step_sz)
        for gp, preds in zip(pending, batch_preds, strict=True):
            if len(preds) != len(gp):
                raise RuntimeError(f"teacher returned {len(preds)} predictions for {len(gp)} positions")
            games_processed += 1
            for pos, pred in zip(gp, preds, strict=True):
                rows.append(
                    build_distill_row(
                        pos, pred, top_k=top_k, max_month=max_month, pre_normalized=pre_norm
                    )
                )
                if progress_every > 0 and len(rows) % progress_every == 0:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    print(
                        f"[distill] {len(rows)} positions across {games_processed} games ({len(rows) / dt:.1f} pos/s)",
                        flush=True,
                    )
        pending = []
        pending_count = 0

    for game in games:
        check_pre_cutoff_month(game.month, max_month)
        if require_verified_human and not game.is_verified_human:
            games_skipped_unverified += 1
            continue

        sampled = sample_game_positions(
            game,
            plies_per_game=plies_per_game,
            min_ply=min_ply,
            include_resign=include_resign,
            seed=seed,
            max_month=max_month,
        )
        if not sampled:
            continue
        if limit is not None:
            remaining = limit - (len(rows) + pending_count)
            if remaining <= 0:
                break
            if len(sampled) > remaining:
                sampled = sampled[:remaining]

        pending.append(sampled)
        pending_count += len(sampled)
        if len(pending) >= super_sz or (limit is not None and len(rows) + pending_count >= limit):
            _flush()
        if limit is not None and len(rows) >= limit:
            break

    _flush()

    elapsed = max(time.perf_counter() - t0, 1e-6)
    stats = _summarize_distill_rows(
        rows,
        teacher_name=teacher.name,
        games_count=games_processed,
        elapsed_s=elapsed,
        top_k=top_k,
        max_month=max_month,
        extra={"games_skipped_unverified": games_skipped_unverified},
    )
    return rows, stats


def _summarize_distill_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    teacher_name: str,
    games_count: int,
    elapsed_s: float,
    top_k: int,
    max_month: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    by_phase: Counter[str] = Counter()
    by_speed: Counter[str] = Counter()
    by_month: Counter[str] = Counter()
    resign_count = 0
    under_30s_count = 0
    think_gt_3s_count = 0
    think_gt_7s_count = 0
    top_k_mass_sum = 0.0

    for row in rows:
        by_phase[str(row["phase"])] += 1
        by_speed[str(row["speed"])] += 1
        by_month[str(row["month"])] += 1
        if row["target_resign"]:
            resign_count += 1
        if row["under_30s"]:
            under_30s_count += 1
        ts = row["target_think_s"]
        if ts is not None:
            if float(ts) > 3.0:
                think_gt_3s_count += 1
            if float(ts) > 7.0:
                think_gt_7s_count += 1
        probs = row["teacher_move_probs"]
        if probs:
            top_k_mass_sum += float(sum(probs))

    n = len(rows)
    manifest: dict[str, Any] = {
        "teacher": teacher_name,
        "max_month": max_month,
        "top_k": top_k,
        "games": games_count,
        "positions": n,
        "resign_positions": resign_count,
        "under_30s_positions": under_30s_count,
        "think_gt_3s_positions": think_gt_3s_count,
        "think_gt_7s_positions": think_gt_7s_count,
        "mean_top_k_prob_mass": round(top_k_mass_sum / n, 6) if n else 0.0,
        "elapsed_s": round(elapsed_s, 3),
        "pos_per_s": round(n / max(elapsed_s, 1e-6), 2),
        "counts_by_phase": dict(sorted(by_phase.items())),
        "counts_by_speed": dict(sorted(by_speed.items())),
        "counts_by_month": dict(sorted(by_month.items())),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _resolve_shard_remote_paths(shard_path: Path, shard_id: str | int | None) -> tuple[str, str]:
    if shard_id is not None:
        sid = f"{shard_id:04d}" if isinstance(shard_id, int) else str(shard_id).strip()
        if not sid:
            raise ValueError("shard_id must not be empty")
        stem = sid if sid.startswith("shard_") else f"shard_{sid}"
    else:
        raw_stem = shard_path.stem
        stem = raw_stem if raw_stem.startswith("shard_") else f"shard_{raw_stem}"
    return f"shards/{stem}.parquet", f"shards/{stem}.manifest.json"


def upload_shard_to_hf(
    shard_path: str | Path,
    repo_id: str,
    *,
    shard_id: str | int | None = None,
    manifest_path: str | Path | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, str]:
    """Upload a distilled Parquet shard and optional manifest to a strictly private HF dataset repo."""
    cleaned_repo = repo_id.strip()
    if not cleaned_repo:
        raise ValueError("repo_id must be a non-empty HuggingFace repository id")

    src = Path(shard_path)
    if not src.is_file():
        raise FileNotFoundError(f"shard parquet does not exist: {src}")

    if api is None:
        resolved_token = token if token is not None else read_hf_token()
        if not resolved_token:
            raise RuntimeError(
                "HuggingFace token not found; set HF_TOKEN or HUGGING_FACE_HUB_TOKEN or log in via huggingface-cli"
            )
        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)

    # Always enforce private=True so distilled teacher shards are never accidentally published.
    api.create_repo(
        repo_id=cleaned_repo,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )

    remote_shard, remote_manifest = _resolve_shard_remote_paths(src, shard_id)
    api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=remote_shard,
        repo_id=cleaned_repo,
        repo_type="dataset",
        commit_message=f"Upload teacher shard {remote_shard}",
    )

    result: dict[str, str] = {
        "repo_id": cleaned_repo,
        "shard_path_in_repo": remote_shard,
    }

    if manifest_path is not None:
        m_src = Path(manifest_path)
        if not m_src.is_file():
            raise FileNotFoundError(f"manifest JSON does not exist: {m_src}")
        api.upload_file(
            path_or_fileobj=str(m_src),
            path_in_repo=remote_manifest,
            repo_id=cleaned_repo,
            repo_type="dataset",
            commit_message=f"Upload teacher manifest {remote_manifest}",
        )
        result["manifest_path_in_repo"] = remote_manifest

    return result


def benchmark_teacher_prefill(
    game_groups: Sequence[Sequence[EvalPosition]],
    teacher: TeacherProtocol,
    *,
    warmup_games: int = 1,
) -> dict[str, Any]:
    """Measure steady-state teacher throughput (pos/s and games/s) across full-game batches."""
    groups = [list(g) for g in game_groups if g]
    if not groups:
        raise ValueError("benchmark_teacher_prefill requires at least one non-empty game group")

    n_warmup = min(max(0, warmup_games), max(0, len(groups) - 1))
    for g in groups[:n_warmup]:
        teacher.score_game(g)

    measured = groups[n_warmup:]
    total_positions = sum(len(g) for g in measured)

    has_cuda = False
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            has_cuda = True
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for g in measured:
        teacher.score_game(g)
    if has_cuda:
        import torch

        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    peak_vram_mb: float | None = None
    if has_cuda:
        import torch

        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    backend = getattr(teacher, "active_backend", teacher.name)
    return {
        "teacher": teacher.name,
        "backend": backend,
        "warmup_games": n_warmup,
        "measured_games": len(measured),
        "measured_positions": total_positions,
        "elapsed_s": round(elapsed, 4),
        "pos_per_s": round(total_positions / elapsed, 2),
        "games_per_s": round(len(measured) / elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
    }


def _synthetic_benchmark_positions(max_month: str = CUTOFF_MONTH) -> list[list[EvalPosition]]:
    sample_moves = (
        "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6",
        "b1c3", "a7a6", "c1e3", "e7e5", "d4b3", "c8e6", "f2f3", "f8e7",
        "d1d2", "e8g8", "e1c1", "b8d7", "g2g4", "b7b5", "h1g1", "b5b4",
        "c3d5", "e6d5", "e4d5", "a6a5", "c1b1", "a5a4", "b3c1", "d8a5",
    )
    sample_clocks = tuple(180.0 - 2.5 * i for i in range(len(sample_moves)))
    groups: list[list[EvalPosition]] = []
    for idx in range(4):
        game = GameRecord(
            game_id=f"bench_game_{idx:02d}",
            month=max_month,
            white=f"w_{idx}",
            black=f"b_{idx}",
            white_elo=1800 + 100 * idx,
            black_elo=1780 + 100 * idx,
            tc_base=180,
            tc_inc=2,
            result="1-0",
            termination="normal",
            moves=sample_moves,
            clocks_after=sample_clocks,
        )
        groups.append(sample_game_positions(game, plies_per_game=12, min_ply=8, max_month=max_month))
    return groups


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate Allie 2.1 full-game soft-logit teacher Parquet shards."
    )
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument(
        "--input-parquet",
        type=Path,
        default=None,
        help="Existing pre-cutoff EvalPosition Parquet file.",
    )
    src.add_argument(
        "--games-jsonl",
        type=Path,
        default=None,
        help="Direct ponder-scan GameRecord .jsonl or .jsonl.gz stream.",
    )
    p.add_argument("--out-parquet", type=Path, default=None, help="Output zstd Parquet shard path.")
    p.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON output path.")
    p.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional private HuggingFace dataset repo (e.g. Honkware/ponder-allie-distill).",
    )
    p.add_argument("--shard-id", type=str, default=None, help="Optional shard id for HF upload naming.")
    p.add_argument("--top-k", type=int, default=MAX_TEACHER_TOP_K, help="Top-K teacher moves (<= 16).")
    p.add_argument(
        "--max-month",
        type=str,
        default=CUTOFF_MONTH,
        help="Strict pre-cutoff YYYY-MM ceiling (raises on month > max_month).",
    )
    p.add_argument(
        "--plies-per-game",
        type=int,
        default=12,
        help="Non-terminal plies sampled per game (0 for all plies >= --min-ply).",
    )
    p.add_argument("--min-ply", type=int, default=8, help="Earliest ply eligible for sampling.")
    p.add_argument(
        "--no-resign",
        action="store_true",
        help="Disable sampling terminal resignation positions from resigned games.",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic ply sampling seed.")
    p.add_argument("--limit", type=int, default=None, help="Optional maximum number of positions.")
    p.add_argument("--skip-games", type=int, default=0, help="Skip first N games in --games-jsonl.")
    p.add_argument("--max-games", type=int, default=None, help="Process at most N games after --skip-games.")
    p.add_argument("--batch-games", type=int, default=16, help="Full games batched per prefill call.")
    p.add_argument("--device", type=str, default=default_device(), help="Torch device (cuda or cpu).")
    p.add_argument("--dtype", type=str, choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--model-repo", type=str, default=HF_REPO, help="HuggingFace repo id for Allie weights.")
    p.add_argument("--mode", type=str, choices=("raw", "calibrated"), default="raw")
    p.add_argument("--no-prefill", action="store_true", help="Force KV-cached model.analyze backend.")
    p.add_argument("--progress-every", type=int, default=500)
    p.add_argument(
        "--verify-bots",
        action="store_true",
        help="Run LichessBotFilter on --games-jsonl accounts >= --bot-verify-min-elo before sampling.",
    )
    p.add_argument("--bot-cache", type=Path, default=None, help="Persistent JSON cache for LichessBotFilter.")
    p.add_argument("--bot-verify-min-elo", type=int, default=2400)
    p.add_argument(
        "--benchmark-prefill",
        action="store_true",
        help="Benchmark full-game prefill/KV throughput and print pos/s metrics without requiring --out-parquet.",
    )
    return p.parse_args(argv)


def _group_positions_by_game(positions: Sequence[EvalPosition]) -> list[list[EvalPosition]]:
    groups: dict[str, list[EvalPosition]] = {}
    for pos in positions:
        groups.setdefault(pos.game_id, []).append(pos)
    return list(groups.values())


def main(argv: Sequence[str] | None = None, *, teacher: TeacherProtocol | None = None) -> int:
    args = parse_args(argv)
    if not (1 <= args.top_k <= MAX_TEACHER_TOP_K):
        raise ValueError(f"--top-k must be in 1..={MAX_TEACHER_TOP_K}, got {args.top_k}")
    if not args.benchmark_prefill:
        if args.input_parquet is None and args.games_jsonl is None:
            raise ValueError("one of --input-parquet or --games-jsonl is required")
        if args.out_parquet is None:
            raise ValueError("--out-parquet is required unless --benchmark-prefill is set")

    active_teacher: TeacherProtocol = (
        teacher
        if teacher is not None
        else AllieFullGameTeacher(
            repo_id=args.model_repo,
            device=args.device,
            dtype=args.dtype,
            mode=args.mode,
            prefer_prefill=not args.no_prefill,
        )
    )

    if args.benchmark_prefill:
        if args.input_parquet is not None:
            positions, _ = load_pre_cutoff_positions_parquet(
                args.input_parquet, max_month=args.max_month
            )
            if args.limit is not None:
                positions = positions[: args.limit]
            groups = _group_positions_by_game(positions)
        elif args.games_jsonl is not None:
            groups = []
            total = 0
            for game in iter_games_jsonl(args.games_jsonl, max_month=args.max_month):
                if not game.is_verified_human:
                    continue
                sampled = sample_game_positions(
                    game,
                    plies_per_game=args.plies_per_game,
                    min_ply=args.min_ply,
                    include_resign=not args.no_resign,
                    seed=args.seed,
                    max_month=args.max_month,
                )
                if not sampled:
                    continue
                if args.limit is not None and total + len(sampled) > args.limit:
                    sampled = sampled[: max(0, args.limit - total)]
                if sampled:
                    groups.append(sampled)
                    total += len(sampled)
                if args.limit is not None and total >= args.limit:
                    break
        else:
            groups = _synthetic_benchmark_positions(max_month=args.max_month)

        report = benchmark_teacher_prefill(groups, active_teacher)
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0

    assert args.out_parquet is not None
    bot_filter_stats: dict[str, int] | None = None

    if args.input_parquet is not None:
        positions, skipped_unverified = load_pre_cutoff_positions_parquet(
            args.input_parquet,
            max_month=args.max_month,
        )
        if args.limit is not None:
            positions = positions[: args.limit]
        rows, manifest = distill_positions(
            positions,
            active_teacher,
            top_k=args.top_k,
            max_month=args.max_month,
            progress_every=args.progress_every,
        )
        manifest["positions_skipped_unverified"] = skipped_unverified
        manifest["input_source"] = str(args.input_parquet)
    else:
        assert args.games_jsonl is not None
        import itertools

        game_iter: Iterable[GameRecord] = iter_games_jsonl(args.games_jsonl, max_month=args.max_month)
        if args.skip_games > 0 or args.max_games is not None:
            stop = None if args.max_games is None else args.skip_games + args.max_games
            game_iter = itertools.islice(game_iter, args.skip_games, stop)
        if args.verify_bots:
            bf = LichessBotFilter(cache_path=args.bot_cache)
            verified_games, bot_filter_stats = bf.filter_games(
                game_iter, min_elo=args.bot_verify_min_elo
            )
            game_iter = verified_games
        rows, manifest = distill_games(
            game_iter,
            active_teacher,
            plies_per_game=args.plies_per_game,
            min_ply=args.min_ply,
            include_resign=not args.no_resign,
            top_k=args.top_k,
            max_month=args.max_month,
            seed=args.seed,
            limit=args.limit,
            progress_every=args.progress_every,
            batch_games=args.batch_games,
        )
        manifest["input_source"] = str(args.games_jsonl)
        manifest["skip_games"] = int(args.skip_games)
        manifest["max_games"] = args.max_games
        if bot_filter_stats is not None:
            manifest["bot_filter_stats"] = bot_filter_stats

    written = write_distill_parquet(rows, args.out_parquet, max_month=args.max_month)
    manifest["output_parquet"] = str(args.out_parquet)
    manifest["rows_written"] = written

    manifest_path = (
        args.manifest if args.manifest is not None else args.out_parquet.with_suffix(".manifest.json")
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.hf_repo:
        upload_info = upload_shard_to_hf(
            args.out_parquet,
            args.hf_repo,
            shard_id=args.shard_id,
            manifest_path=manifest_path,
        )
        manifest["hf_upload"] = upload_info
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[distill] wrote {written} rows ({manifest['pos_per_s']} pos/s) -> {args.out_parquet}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
