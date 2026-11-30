from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import chess
import numpy as np

from ponder.eval.adapters.base import (
    ADAPTER_REGISTRY,
    BaseAdapter,
    normalize_legal_probs,
)
from ponder.models.sys1.encoding import (
    CANONICAL_MOVES,
    MOVE_TO_IDX,
    VOCAB_SIZE,
    canonicalize_move,
    encode_position,
    think_probs_to_seconds,
    uncanonicalize_move,
)
from ponder.schema import EvalPosition, Prediction

if TYPE_CHECKING:
    import torch
    from ponder.models.sys1.arch import PonderSys1Model


def unpack_encoded_position(
    enc: Any,
    pos: EvalPosition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    """Extract arrays and perspective flip flag from encode_position() output."""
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

    board_arr = np.asarray(board_feats, dtype=np.float32)
    temporal_arr = np.asarray(temporal_feats, dtype=np.float32)
    hist_arr = None if history_feats is None else np.asarray(history_feats, dtype=np.float32)
    mask_arr = None if history_mask is None else np.asarray(history_mask, dtype=np.bool_)
    return board_arr, temporal_arr, hist_arr, mask_arr, bool(flip)


def _extract_ema_weights(payload: dict[str, Any]) -> dict[str, Any] | None:
    ema_obj = payload.get("ema")
    if ema_obj is None:
        ema_obj = payload.get("ema_state_dict")
    if not isinstance(ema_obj, dict) or not ema_obj:
        return None
    if "shadow" in ema_obj and isinstance(ema_obj["shadow"], dict):
        return ema_obj["shadow"]
    return ema_obj


def load_sys1_model_for_inference(
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[PonderSys1Model, dict[str, Any]]:
    """Load PonderSys1Model from a checkpoint, preferring EMA weights when present."""
    import torch
    from ponder.models.sys1.arch import PonderSys1Model, Sys1Config

    path = Path(checkpoint_path)
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected checkpoint payload type {type(payload).__name__} at {path}")

    if hasattr(PonderSys1Model, "load_checkpoint") and "state_dict" in payload:
        model = PonderSys1Model.load_checkpoint(path, map_location=map_location)
    else:
        raw_cfg = payload["config"]
        cfg = (
            raw_cfg
            if isinstance(raw_cfg, Sys1Config)
            else Sys1Config(**raw_cfg)
        )
        model = PonderSys1Model(cfg)
        model.load_state_dict(payload["state_dict"])

    if use_ema:
        ema_weights = _extract_ema_weights(payload)
        if ema_weights is not None:
            model_state = model.state_dict()
            merged: dict[str, torch.Tensor] = {}
            for key, tensor in model_state.items():
                if key in ema_weights:
                    merged[key] = ema_weights[key].to(device=tensor.device, dtype=tensor.dtype)
                else:
                    merged[key] = tensor
            model.load_state_dict(merged, strict=True)

    metadata = dict(payload.get("metadata", {}))
    return model, metadata


class PonderSys1Adapter(BaseAdapter):
    """Inference adapter for Ponder System-1 models (fixed_gab, history_gab, looped_gab)."""

    name: str = "ponder_sys1"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        checkpoint_path: str | Path | None = None,
        model: PonderSys1Model | None = None,
        device: str = "auto",
        batch_size: int = 128,
        use_ema: bool = True,
        use_bf16: bool = False,
        name: str | None = None,
    ) -> None:
        ckpt = checkpoint_path if checkpoint_path is not None else checkpoint
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self._device_spec = device
        self.device: Any = None
        self.batch_size = int(batch_size)
        self.use_ema = bool(use_ema)
        self._want_bf16 = bool(use_bf16)
        self.use_bf16 = False
        self.metadata: dict[str, Any] = {}
        self._checkpoint_path: str | Path | None = ckpt
        self.model: PonderSys1Model | None = None

        if model is not None or ckpt is not None:
            self._init_device()
            if model is not None:
                self.model = model.to(self.device).eval()
            else:
                assert ckpt is not None
                loaded, meta = load_sys1_model_for_inference(
                    ckpt,
                    map_location=self.device,
                    use_ema=self.use_ema,
                )
                self.model = loaded.to(self.device).eval()
                self.metadata = meta

        arm = getattr(getattr(self.model, "config", None), "arm", None)
        if name is not None:
            self.name = name
        elif arm:
            self.name = f"ponder_sys1_{arm}"
        else:
            self.name = "ponder_sys1"

    def _init_device(self) -> None:
        import torch

        if self._device_spec == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = self._device_spec
        self.device = torch.device(resolved)
        self.use_bf16 = self._want_bf16 and self.device.type == "cuda"

    def _ensure_model(self) -> PonderSys1Model:
        if self.model is not None:
            return self.model
        if self._checkpoint_path is None:
            raise ValueError("PonderSys1Adapter requires either checkpoint path or model instance")
        self._init_device()
        loaded, meta = load_sys1_model_for_inference(
            self._checkpoint_path,
            map_location=self.device,
            use_ema=self.use_ema,
        )
        self.model = loaded.to(self.device).eval()
        self.metadata = meta
        return self.model

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        if not positions:
            return []
        self._ensure_model()

        results: list[Prediction] = []
        for start in range(0, len(positions), self.batch_size):
            chunk = positions[start : start + self.batch_size]
            results.extend(self._predict_chunk(chunk))
        return results

    def _predict_chunk(self, chunk: list[EvalPosition]) -> list[Prediction]:
        import torch
        import torch.nn.functional as F

        assert self.model is not None
        boards: list[chess.Board] = []
        flips: list[bool] = []
        board_list: list[np.ndarray] = []
        temporal_list: list[np.ndarray] = []
        hist_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        has_history = True

        for pos in chunk:
            board = chess.Board(pos.fen)
            boards.append(board)
            enc = encode_position(pos)
            b_arr, t_arr, h_arr, m_arr, flip = unpack_encoded_position(enc, pos)
            board_list.append(b_arr)
            temporal_list.append(t_arr)
            flips.append(flip)
            if h_arr is None or m_arr is None:
                has_history = False
            else:
                hist_list.append(h_arr)
                mask_list.append(m_arr)

        board_t = torch.from_numpy(np.stack(board_list, axis=0)).to(self.device)
        temporal_t = torch.from_numpy(np.stack(temporal_list, axis=0)).to(self.device)
        hist_t = (
            torch.from_numpy(np.stack(hist_list, axis=0)).to(self.device)
            if has_history and hist_list
            else None
        )
        mask_t = (
            torch.from_numpy(np.stack(mask_list, axis=0)).to(self.device)
            if has_history and mask_list
            else None
        )

        with torch.no_grad():
            if self.use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = self.model(
                        board_t,
                        temporal_t,
                        history_feats=hist_t,
                        history_mask=mask_t,
                    )
            else:
                out = self.model(
                    board_t,
                    temporal_t,
                    history_feats=hist_t,
                    history_mask=mask_t,
                )

            policy_logits = out.policy_logits.float().cpu()
            wdl_probs_batch = F.softmax(out.wdl_logits.float(), dim=-1).cpu().numpy()
            resign_probs_batch = torch.sigmoid(out.resign_logit.float()).cpu().numpy()
            think_probs_batch = F.softmax(out.think_logits.float(), dim=-1).cpu().numpy()

        preds: list[Prediction] = []
        for idx, (board, flip) in enumerate(zip(boards, flips, strict=True)):
            legal_pairs: list[tuple[str, int]] = []
            for mv in board.legal_moves:
                real_uci = mv.uci()
                canon_uci = canonicalize_move(real_uci, flip)
                move_idx = MOVE_TO_IDX.get(canon_uci)
                if move_idx is not None:
                    # Queen promotions map to 4-char canonical entries; preserve the legal 'q' suffix.
                    unflipped = uncanonicalize_move(CANONICAL_MOVES[move_idx], flip)
                    mapped_uci = real_uci if len(real_uci) == 5 and real_uci.endswith("q") else unflipped
                    legal_pairs.append((mapped_uci, move_idx))

            raw_probs: dict[str, float] = {}
            if legal_pairs:
                logits_row = policy_logits[idx]
                legal_indices = [m_idx for _, m_idx in legal_pairs]
                legal_mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
                legal_mask[legal_indices] = True
                masked = logits_row.masked_fill(~legal_mask, -1e9)
                probs = F.softmax(masked, dim=-1)
                for real_uci, move_idx in legal_pairs:
                    raw_probs[real_uci] = float(probs[move_idx].item())

            move_probs = normalize_legal_probs(board, raw_probs)

            wdl_row = wdl_probs_batch[idx]
            wdl_sum = float(wdl_row.sum())
            if wdl_sum > 0.0:
                wdl = (
                    float(wdl_row[0] / wdl_sum),
                    float(wdl_row[1] / wdl_sum),
                    float(wdl_row[2] / wdl_sum),
                )
            else:
                wdl = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

            resign_prob = float(np.clip(resign_probs_batch[idx], 0.0, 1.0))
            think_s = float(think_probs_to_seconds(think_probs_batch[idx]))

            preds.append(
                Prediction(
                    move_probs=move_probs,
                    wdl=wdl,
                    think_s=think_s,
                    resign_prob=resign_prob,
                )
            )
        return preds


INSTALL_HINT = "pip install torch python-chess"

ADAPTER_REGISTRY.setdefault(
    "ponder_sys1",
    ("ponder.eval.adapters.ponder_sys1", "PonderSys1Adapter", {}),
)
