from __future__ import annotations

from pathlib import Path
from typing import Any

import chess

from ponder.eval.adapters.base import (
    BaseAdapter,
    board_from_position,
    normalize_legal_probs,
    white_black_elos,
)
from ponder.schema import EvalPosition, Prediction, coarse_speed

HF_REPO = "ChessDS/DSC-150M"
VALID_TIME_CONTROLS = ("bullet", "blitz", "rapid", "classical")
VALID_RATING_SYSTEMS = ("fide", "lichess", "other")
VALID_VENUES = ("otb", "online")
INSTALL_HINT = "pip install git+https://github.com/ChessDS/chessds-dsc.git"


def dsc_time_control(speed: str) -> str:
    """Map Ponder speed bucket to chessds_dsc TIME_CONTROLS ('bullet', 'blitz', 'rapid', 'classical')."""
    tc = coarse_speed(speed.strip().lower())
    if tc in VALID_TIME_CONTROLS:
        return tc
    return "classical"


def dsc_rating_system_and_venue(venue: str) -> tuple[str, str]:
    """Map Ponder venue string to chessds_dsc (rating_system, venue) pair."""
    v = venue.strip().lower()
    if v == "lichess":
        return "lichess", "online"
    if v in {"fide", "otb"}:
        return "fide", "otb"
    return "other", "online"


def prepare_dsc_input(pos: EvalPosition) -> dict[str, Any]:
    """Convert EvalPosition into exact kwargs for chessds_dsc.PositionInput."""
    board = board_from_position(pos)
    white_elo, black_elo = white_black_elos(pos, board.turn == chess.WHITE)
    rsys, dsc_venue = dsc_rating_system_and_venue(pos.venue)
    return {
        "board": board,
        "white_elo": float(white_elo),
        "black_elo": float(black_elo),
        "time_control": dsc_time_control(pos.speed),
        "rating_system": rsys,
        "venue": dsc_venue,
    }


class DSCAdapter(BaseAdapter):
    """Adapter for ChessDS/chessds-dsc (DSC-150M / DSC-79M / DSC-23M)."""

    def __init__(
        self,
        *,
        model_id: str = "dsc-150m",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        batch_size: int = 256,
        model: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.device = device
        self.batch_size = int(batch_size)
        self._model = model
        self.name = model_id.replace("-", "_")

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from chessds_dsc import DSC

        self._model = DSC.load(
            self.model_id,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
        )
        return self._model

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        from chessds_dsc import PositionInput

        model = self._ensure_model()
        out: list[Prediction] = []

        for start in range(0, len(positions), self.batch_size):
            chunk = positions[start : start + self.batch_size]
            boards: list[chess.Board] = []
            items: list[Any] = []
            for pos in chunk:
                kwargs = prepare_dsc_input(pos)
                boards.append(kwargs["board"])
                items.append(PositionInput(**kwargs))

            preds = model.predict_batch(items)
            for board, pred in zip(boards, preds):
                move_probs = normalize_legal_probs(board, pred.moves)
                wdl = (float(pred.wdl.win), float(pred.wdl.draw), float(pred.wdl.loss))
                out.append(
                    Prediction(
                        move_probs=move_probs,
                        wdl=wdl,
                        think_s=None,
                        resign_prob=None,
                    )
                )
        return out
