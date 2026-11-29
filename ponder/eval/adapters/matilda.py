from __future__ import annotations

from collections import deque
from typing import Any

import chess

from ponder.eval.adapters.base import BaseAdapter, normalize_legal_probs
from ponder.schema import EvalPosition, Prediction

REPO = "GarryChess/matilda-uci"
DEFAULT_CHECKPOINT = "checkpoints/base_3k.pt"
TRAINED_MAIA3_MODEL = "23m"
HISTORY_PLIES = 7  # Preceding FENs passed alongside current board (matches matilda_policy._HISTORY_PLIES)
INSTALL_HINT = "pip install matilda-uci"


def matilda_history_fens(
    pos: EvalPosition,
    *,
    plies: int = HISTORY_PLIES,
) -> tuple[chess.Board, list[str]]:
    """Build (final_board, preceding_fens_oldest_first) matching matilda_policy.board_history_fens."""
    if not pos.moves_prefix:
        return chess.Board(pos.fen), []
    board = chess.Board()
    prev_fens: deque[str] = deque(maxlen=plies)
    for uci in pos.moves_prefix:
        prev_fens.append(board.fen())
        board.push_uci(uci)
    return board, list(prev_fens)


def prepare_matilda_inputs(pos: EvalPosition) -> dict[str, Any]:
    """Convert EvalPosition into exact kwargs for MatildaModel.predict()."""
    board, history_fens = matilda_history_fens(pos, plies=HISTORY_PLIES)
    return {
        "board": board,
        "board_history": history_fens,
        "elo_self": int(pos.self_elo),
        "elo_oppo": int(pos.opp_elo),
        "tc_base": float(pos.tc_base),
        "tc_inc": float(pos.tc_inc),
    }


class MatildaAdapter(BaseAdapter):
    """Adapter for GarryChess/matilda-uci (MatildaModel + optional UciSearchController)."""

    def __init__(
        self,
        *,
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "cuda",
        maia3_model: str = TRAINED_MAIA3_MODEL,
        engine_cmd: str | None = None,
        engine_depth: int = 12,
        engine_nodes: int = 0,
        engine_timeout_s: float | None = None,
        pid: int | None = None,
        model: Any | None = None,
        controller: Any | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.maia3_model = maia3_model
        self.engine_cmd = engine_cmd
        self.engine_depth = int(engine_depth)
        self.engine_nodes = int(engine_nodes)
        self.engine_timeout_s = engine_timeout_s
        self.pid = pid
        self._model = model
        self._controller = controller
        self._owns_controller = False
        self.name = "matilda"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        from matilda_uci.matilda.inference import MatildaModel

        self._model = MatildaModel(
            checkpoint=self.checkpoint,
            device=self.device,
            maia3_model=self.maia3_model,
        )
        return self._model

    def _ensure_controller(self) -> Any:
        if self._controller is not None or not self.engine_cmd:
            return self._controller
        from matilda_uci.matilda.search import UciSearchController

        self._controller = UciSearchController(
            cmd=self.engine_cmd,
            depth=self.engine_depth,
            nodes=self.engine_nodes,
            timeout_s=self.engine_timeout_s,
        )
        self._owns_controller = True
        return self._controller

    def close(self) -> None:
        if self._owns_controller and self._controller is not None:
            self._controller.close()
            self._controller = None
            self._owns_controller = False

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        model = self._ensure_model()
        controller = self._ensure_controller()
        out: list[Prediction] = []

        for pos in positions:
            inp = prepare_matilda_inputs(pos)
            board: chess.Board = inp["board"]
            if not any(board.legal_moves):
                out.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            pred = model.predict(
                board,
                board_history=inp["board_history"],
                elo_self=inp["elo_self"],
                elo_oppo=inp["elo_oppo"],
                tc_base=inp["tc_base"],
                tc_inc=inp["tc_inc"],
                controller=controller,
                pid=self.pid,
            )
            if pred is None:
                out.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            move_probs = normalize_legal_probs(board, pred.move_probs)
            out.append(
                Prediction(
                    move_probs=move_probs,
                    wdl=None,
                    think_s=None,
                    resign_prob=None,
                )
            )
        return out
