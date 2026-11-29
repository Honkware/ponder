from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import chess
import numpy as np

from ponder.eval.adapters.base import (
    BaseAdapter,
    board_from_position,
    normalize_legal_probs,
    white_black_elos,
)
from ponder.schema import EvalPosition, Prediction

HF_REPO = "yimingzhang/allie-2.1"
MAX_MOVES_PLIES = 1014  # CONTEXT=1025 minus HEADER=11 in upstream tokens.py
INSTALL_HINT = (
    "pip install 'transformers>=4.46' 'safetensors>=0.4' 'huggingface-hub>=0.26' "
    "'torch>=2.5' python-chess"
)

# Verified constants from y0mingzhang/allie src/allie/lichess/calibration.py
# (BETA0, GAMMA, DELTA, ETA, FLOOR) indexed by format: 0=bullet, 1=blitz, 2=rapid, 3=classical.
ALLIE_CALIBRATION_RULES: tuple[tuple[float, float, float, float, float], ...] = (
    (0.1, 2.0, 1.0, 0.5, 0.1),
    (0.196, 2.5, 1.0, 0.5, 0.2),
    (0.125, 3.0, 0.5, 0.25, 0.1),
    (0.196, 3.0, 0.5, 0.0, 0.0),
)
ALLIE_READ_SQUASH = 0.98
ALLIE_VIEW_WHITE_ELO = 3000
ALLIE_VIEW_BLACK_ELO = 3000
ALLIE_VIEW_TC = (1800, 20)

# Verified constants from y0mingzhang/allie src/allie/lichess/behaviour.json
_RESIGN_COEF = np.array(
    [
        -8.14519,
        1.17565,
        0.00969,
        0.15166,
        -0.88573,
        0.02896,
        0.83274,
        -0.81563,
        -0.11689,
        -0.55561,
        1.11255,
        1.17565,
        -1.22775,
        -0.10739,
        -0.44824,
        0.05651,
        -1.25076,
        0.35275,
        0.27042,
        -0.64565,
        0.43465,
        -0.70439,
        0.68331,
    ],
    dtype=np.float64,
)
_RESIGN_KNOTS = (0.5, 0.7, 0.85, 0.95, 0.99, 0.999)
_RESIGN_FLOOR = 0.566
_RESIGN_MIN_PLY = 20


def allie_format_index(speed: str) -> int:
    """Map Ponder speed bucket to Allie's format index (0=bullet, 1=blitz, 2=rapid, 3=classical)."""
    if speed == "bullet":
        return 0
    if speed == "blitz":
        return 1
    if speed.startswith("rapid"):
        return 2
    return 3


def _logit(p: float) -> float:
    clamped = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(clamped / (1.0 - clamped))


def allie_resign_prob(
    wdl: tuple[float, float, float],
    ply: int,
    elo: int,
    speed: str,
    clock_s: float | None,
    tc_base: int,
    *,
    on_turn: bool = True,
) -> float:
    """Compute Allie 2.1's calibrated per-position resignation probability."""
    w, d, loss = wdl
    if ply < _RESIGN_MIN_PLY or loss < _RESIGN_FLOOR:
        return 0.0
    fmt = allie_format_index(speed)
    left = 1.0 if (tc_base <= 0 or clock_s is None) else min(max(clock_s / tc_base, 0.0), 1.5)
    base_feats = [
        1.0,
        _logit(loss),
        _logit(w),
        _logit(d),
        min(ply, 200) / 100.0,
        (elo - 1500.0) / 500.0,
        left,
        float(fmt == 0),
        float(fmt == 2),
        float(fmt == 3),
        float(on_turn),
    ]
    z_loss = _logit(loss)
    hinges = [max(0.0, z_loss - _logit(k)) for k in _RESIGN_KNOTS]
    feats = np.array(base_feats + hinges + [float(on_turn) * h for h in hinges], dtype=np.float64)
    z = float(np.dot(_RESIGN_COEF, feats))
    z = min(max(z, -50.0), 50.0)
    return 1.0 / (1.0 + math.exp(-z))


def allie_calibration_beta(rating: int, think_s: float | None, speed: str) -> float:
    """Compute Allie 2.1's KL-tilt strength beta(R, t, format) from calibration.py."""
    b0, g, d, e, floor = ALLIE_CALIBRATION_RULES[allie_format_index(speed)]
    t = max(float(think_s), 0.1) if think_s is not None else 1.0
    x = (float(rating) - 1700.0) / 1000.0
    return float(b0 * math.exp(g * x) * (t / 10.0) ** (d + e * x) + floor)


def allie_log_odds_from_child_wdl(child_wdl: tuple[float, float, float]) -> float:
    """Convert opponent-POV child (W, D, L) to mover-POV squashed log-odds value."""
    child_w, _child_d, child_l = child_wdl
    mover_margin = float(child_l) - float(child_w)
    clamped = min(max(ALLIE_READ_SQUASH * mover_margin, -0.999999), 0.999999)
    return float(math.atanh(clamped))


def allie_kl_tilt(
    prior: Mapping[str, float],
    child_values: Mapping[str, float],
    beta: float,
) -> dict[str, float]:
    """Tilt a move prior by exp(beta * v), matching Allie's calibration.tilt()."""
    if not prior:
        return {}
    moves = list(prior.keys())
    p = np.array([max(float(prior[m]), 1e-300) for m in moves], dtype=np.float64)
    v = np.array([float(child_values.get(m, 0.0)) for m in moves], dtype=np.float64)
    logits = np.log(p) + float(beta) * v
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    order = np.argsort(-probs)
    return {moves[int(i)]: float(probs[int(i)]) for i in order}


def prepare_allie_inputs(pos: EvalPosition) -> dict[str, Any]:
    """Convert EvalPosition into exact kwargs for AllieModel.analyze()."""
    if len(pos.moves_prefix) > MAX_MOVES_PLIES:
        raise ValueError(
            f"Allie context supports at most {MAX_MOVES_PLIES} plies, got {len(pos.moves_prefix)}"
        )
    board = board_from_position(pos)
    white_elo, black_elo = white_black_elos(pos, board.turn == chess.WHITE)
    time_control = (int(pos.tc_base), int(pos.tc_inc)) if pos.tc_base > 0 else None
    clocks: list[int] | None = None
    if pos.clocks_prefix and len(pos.clocks_prefix) == len(pos.moves_prefix):
        clocks = [int(round(c)) for c in pos.clocks_prefix]
    return {
        "moves": list(pos.moves_prefix),
        "white_elo": white_elo,
        "black_elo": black_elo,
        "time_control": time_control,
        "clocks": clocks,
    }


def _normalize_mode(mode: str) -> str:
    key = mode.strip().lower()
    if key == "raw":
        return "raw"
    if key in {"calibrated", "calibrated_pikl"}:
        return "calibrated"
    raise ValueError(f"unsupported Allie mode {mode!r}; expected 'raw' or 'calibrated'")


class AllieAdapter(BaseAdapter):
    """Adapter for yimingzhang/allie-2.1 using HuggingFace AutoModel (trust_remote_code=True)."""

    def __init__(
        self,
        *,
        repo_id: str = HF_REPO,
        device: str = "cuda",
        mode: str = "raw",
        dtype: str = "bfloat16",
        active_experts: int | None = None,
        int8: bool | None = None,
        backend: str | None = None,
        top_k_search: int = 12,
        token: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.device = device
        self.mode = _normalize_mode(mode)
        self.dtype = dtype
        self.active_experts = active_experts
        self.int8 = int8
        self.backend = backend
        self.top_k_search = int(top_k_search)
        self.token = token
        self._model = model
        self.name = "allie_2_1" if self.mode == "raw" else "allie_2_1_calibrated"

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
        if self.token is not None:
            kwargs["token"] = self.token
        self._model = AutoModel.from_pretrained(self.repo_id, **kwargs)
        return self._model

    def _predict_one(self, pos: EvalPosition) -> Prediction:
        board = board_from_position(pos)
        if not any(board.legal_moves):
            return Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None)

        model = self._ensure_model()
        inp = prepare_allie_inputs(pos)
        out = model.analyze(
            moves=inp["moves"],
            white_elo=inp["white_elo"],
            black_elo=inp["black_elo"],
            time_control=inp["time_control"],
            clocks=inp["clocks"],
        )
        prior = normalize_legal_probs(board, out["moves"])
        w, d, loss = (float(x) for x in out["wdl"])
        wdl = (w, d, loss)
        think_s = None if out["think_time"] is None else float(out["think_time"])
        resign_p = allie_resign_prob(
            wdl,
            pos.ply,
            pos.self_elo,
            pos.speed,
            pos.self_clock_before,
            pos.tc_base,
        )

        if self.mode == "calibrated" and len(prior) > 1 and len(inp["moves"]) < MAX_MOVES_PLIES:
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
                        moves=[*inp["moves"], uci],
                        white_elo=ALLIE_VIEW_WHITE_ELO,
                        black_elo=ALLIE_VIEW_BLACK_ELO,
                        time_control=ALLIE_VIEW_TC,
                        clocks=None,
                    )
                    cw, cd, cl = (float(x) for x in child_out["wdl"])
                    child_values[uci] = allie_log_odds_from_child_wdl((cw, cd, cl))
            tilted = allie_kl_tilt(prior, child_values, beta)
            move_probs = normalize_legal_probs(board, tilted)
        else:
            move_probs = prior

        return Prediction(
            move_probs=move_probs,
            wdl=wdl,
            think_s=think_s,
            resign_prob=resign_p,
        )

    def predict(self, pos: EvalPosition) -> Prediction:
        return self._predict_one(pos)

    def score_game(self, positions: list[EvalPosition]) -> list[Prediction]:
        """Score positions from one game in ascending ply order to reuse Allie's KV cache."""
        if not positions:
            return []
        order = sorted(range(len(positions)), key=lambda idx: positions[idx].ply)
        preds: list[Prediction | None] = [None] * len(positions)
        for idx in order:
            preds[idx] = self._predict_one(positions[idx])
        return [p for p in preds if p is not None]

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        """Group positions by game_id and score each game in ply order for KV cache reuse."""
        if not positions:
            return []
        by_game: dict[str, list[int]] = {}
        for idx, pos in enumerate(positions):
            by_game.setdefault(pos.game_id, []).append(idx)

        out: list[Prediction | None] = [None] * len(positions)
        for indices in by_game.values():
            game_positions = [positions[i] for i in indices]
            game_preds = self.score_game(game_positions)
            for orig_idx, pred in zip(indices, game_preds):
                out[orig_idx] = pred
        return [p for p in out if p is not None]
