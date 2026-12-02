"""Shared pure-ONNX inference engine wrapper for Ponder UCI and Lichess bot runtimes."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ponder.eval.adapters.base import BaseAdapter
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.export.onnx_runtime import OnnxSys1Adapter, OnnxSys2Reranker
from ponder.models.sys2.hpd_proj import HpdInfoProjector
from ponder.schema import EvalPosition, Prediction

DEFAULT_MODEL_REPO = "Honkware/ponder-51m"
DEFAULT_SYS1_FILE = "ponder_51m_int8.onnx"
DEFAULT_SYS2_FILE = "ponder_51m_sys2_l128_3l.onnx"


@dataclass(frozen=True)
class EngineDecision:
    """Single-move decision bundle returned by PonderEngine.select_move."""

    move_uci: str
    prediction: Prediction
    ordered_moves: tuple[tuple[str, float], ...]
    think_s: float
    resign_prob: float


def resolve_artifact(path_or_file: str | Path, *, repo_id: str = DEFAULT_MODEL_REPO) -> Path:
    """Return a local file path directly, or download it from Hugging Face Hub if absent."""
    local = Path(path_or_file)
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=repo_id, filename=str(path_or_file), repo_type="model")
    return Path(downloaded)


def parse_horizon_flags(spec: str) -> tuple[bool, bool, bool, bool]:
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if len(parts) != 4:
        raise ValueError(f"expected 4 comma-separated horizon flags (e.g. '1,1,1,0'), got {spec!r}")
    return (bool(int(parts[0])), bool(int(parts[1])), bool(int(parts[2])), bool(int(parts[3])))


def sample_move_from_probs(
    move_probs: dict[str, float],
    *,
    temperature: float = 1.0,
    top_p: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[str, tuple[tuple[str, float], ...]]:
    """Sample or argmax a legal UCI move with optional temperature and nucleus (top-p) filtering."""
    if not move_probs:
        raise ValueError("move_probs must be non-empty")
    ordered = tuple(sorted(move_probs.items(), key=lambda kv: (-kv[1], kv[0])))
    if temperature <= 1e-6 or len(ordered) == 1:
        return ordered[0][0], ordered

    moves = [m for m, _ in ordered]
    probs = np.array([max(float(p), 1e-12) for _, p in ordered], dtype=np.float64)
    if abs(temperature - 1.0) > 1e-6:
        logits = np.log(probs) / float(temperature)
        logits -= logits.max()
        probs = np.exp(logits)
    probs /= probs.sum()

    if 0.0 < top_p < 1.0:
        cum = np.cumsum(probs)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, len(probs)))
        moves = moves[:cutoff]
        probs = probs[:cutoff]
        probs /= probs.sum()

    gen = rng if rng is not None else np.random.default_rng()
    idx = int(gen.choice(len(moves), p=probs))
    return moves[idx], ordered


def wdl_to_cp(wdl: tuple[float, float, float] | None) -> int:
    """Convert side-to-move WDL probabilities to an approximate centipawn score for UCI GUIs."""
    if wdl is None:
        return 0
    expected = float(wdl[0]) + 0.5 * float(wdl[1])
    clipped = min(max(expected, 1e-4), 1.0 - 1e-4)
    cp = int(round(111.7 * math.tan(1.5620688421 * (2.0 * clipped - 1.0))))
    return max(-10000, min(10000, cp))


def safe_sleep_seconds(
    pred_think_s: float,
    *,
    remaining_s: float | None,
    inc_s: float = 0.0,
    move_overhead_s: float = 0.5,
    max_sleep_s: float = 45.0,
) -> float:
    """Clamp predicted human think time safely against remaining clock and network overhead."""
    target = max(0.0, min(float(pred_think_s), float(max_sleep_s)))
    if remaining_s is None:
        return target
    avail = max(0.0, float(remaining_s) - float(move_overhead_s))
    if avail <= 3.0:
        return 0.0
    if inc_s <= 0.0:
        cap = min(avail * 0.25, max(0.0, avail - 2.0))
    else:
        cap = min(avail * 0.35 + 0.75 * float(inc_s), max(0.0, avail - 1.0))
    return max(0.0, min(target, cap))


class PonderEngine:
    """Thread-safe pure-ONNX Ponder engine supporting optional System-2 and HPD projection."""

    def __init__(
        self,
        adapter: BaseAdapter,
        *,
        name: str = "Ponder-51M",
    ) -> None:
        self.adapter = adapter
        self.name = name
        self._lock = threading.Lock()

    @classmethod
    def from_onnx(
        cls,
        *,
        repo_id: str = DEFAULT_MODEL_REPO,
        sys1_file: str | Path = DEFAULT_SYS1_FILE,
        sys2_file: str | Path | None = None,
        hpd_file: str | Path | None = None,
        stockfish_path: str | Path | None = None,
        keep_horizons: tuple[bool, bool, bool, bool] = (True, True, True, False),
        threads: int | None = None,
        sf_hash_mb: int = 32,
        elo_tactical_floor: int = 2000,
        elo_tactical_max_beta: float = 0.0,
        name: str | None = None,
    ) -> PonderEngine:
        sys1_path = resolve_artifact(sys1_file, repo_id=repo_id)
        sys1 = OnnxSys1Adapter(sys1_path, batch_size=1, threads=threads)
        adapter: BaseAdapter = sys1

        if sys2_file:
            sys2_path = resolve_artifact(sys2_file, repo_id=repo_id)
            reranker = OnnxSys2Reranker(sys2_path, threads=1)
            hpd = None
            if hpd_file:
                hpd_path = resolve_artifact(hpd_file, repo_id=repo_id)
                hpd = HpdInfoProjector.load_json(hpd_path)
            sf_resolved: str | Path | None = None
            if stockfish_path:
                sf_p = Path(stockfish_path)
                sf_resolved = sf_p if sf_p.exists() else str(stockfish_path)
            adapter = Sys2RerankedAdapter(
                sys1,
                reranker,
                stockfish_path=sf_resolved,
                keep_horizons=keep_horizons,
                hpd_projector=hpd,
                sf_hash_mb=sf_hash_mb,
                elo_tactical_floor=elo_tactical_floor,
                elo_tactical_max_beta=elo_tactical_max_beta,
            )

        engine_name = name or f"Ponder ({sys1_path.stem})"
        return cls(adapter, name=engine_name)

    def predict(self, pos: EvalPosition) -> Prediction:
        with self._lock:
            return self.adapter.predict(pos)

    def select_move(
        self,
        pos: EvalPosition,
        *,
        temperature: float = 1.0,
        top_p: float = 0.95,
        rng: np.random.Generator | None = None,
    ) -> EngineDecision:
        pred = self.predict(pos)
        move_uci, ordered = sample_move_from_probs(
            pred.move_probs,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
        think_s = 0.0 if pred.think_s is None else float(pred.think_s)
        resign_prob = 0.0 if pred.resign_prob is None else float(pred.resign_prob)
        return EngineDecision(
            move_uci=move_uci,
            prediction=pred,
            ordered_moves=ordered,
            think_s=think_s,
            resign_prob=resign_prob,
        )

    def close(self) -> None:
        with self._lock:
            if hasattr(self.adapter, "close"):
                self.adapter.close()
