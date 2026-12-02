from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import chess
import numpy as np

from ponder.eval.adapters.base import BaseAdapter, normalize_legal_probs
from ponder.export.onnx_runtime import OnnxSys2Reranker, bounded_think_time_scalar
from ponder.models.sys2.features import (
    HORIZONS,
    MAX_CANDIDATES,
    MultiHorizonStockfish,
    apply_horizon_mask,
    extract_candidate_features,
)
from ponder.models.sys2.hpd_proj import HpdInfoProjector, build_hpd_features
from ponder.schema import EvalPosition, Prediction, coarse_speed

if TYPE_CHECKING:
    from ponder.models.sys2.reranker import PonderSys2Reranker


def hpd_elo_band(elo: int) -> str:
    if elo < 1200:
        return "under_1200"
    if elo < 1600:
        return "1200_1599"
    if elo < 2000:
        return "1600_1999"
    if elo < 2400:
        return "2000_2399"
    return "2400_plus"


class Sys2RerankedAdapter(BaseAdapter):
    """Wraps any System-1 BaseAdapter with PonderSys2Reranker or OnnxSys2Reranker, optional MultiHorizonStockfish, and optional HpdInfoProjector."""

    def __init__(
        self,
        base_adapter: BaseAdapter,
        reranker: PonderSys2Reranker | OnnxSys2Reranker,
        *,
        stockfish_path: str | Path | None = None,
        horizons: tuple[int, ...] = HORIZONS,
        keep_horizons: tuple[bool, bool, bool, bool] = (True, True, True, True),
        hpd_projector: HpdInfoProjector | None = None,
        style_vec: np.ndarray | None = None,
        device: str = "cpu",
        sf_hash_mb: int = 32,
        elo_tactical_floor: int = 2000,
        elo_tactical_max_beta: float = 0.0,
        name: str | None = None,
    ) -> None:
        self.base_adapter = base_adapter
        self._is_onnx_reranker = isinstance(reranker, OnnxSys2Reranker)
        self.reranker: Any = reranker if self._is_onnx_reranker else reranker.to(device).eval()
        self.device = device
        self.horizons = tuple(horizons)
        self.keep_horizons = tuple(bool(x) for x in keep_horizons)
        self.hpd_projector = hpd_projector
        self.style_vec = None if style_vec is None else np.asarray(style_vec, dtype=np.float32)
        self.elo_tactical_floor = int(elo_tactical_floor)
        self.elo_tactical_max_beta = max(0.0, float(elo_tactical_max_beta))
        self.name = name or f"{base_adapter.name}_sys2"
        self.blunder_reply_nodes = 0
        self.fast_path_top1 = 0.92
        self.dynamic_cand_cum_prob = 0.99
        self.min_candidates = 4
        self.max_live_candidates = min(12, MAX_CANDIDATES)
        self._sf: MultiHorizonStockfish | None = None
        if stockfish_path is not None and any(self.keep_horizons):
            active_horizons = tuple(
                h for h, keep in zip(self.horizons, self.keep_horizons, strict=True) if keep
            )
            self._sf = MultiHorizonStockfish(
                stockfish_path,
                horizons=active_horizons,
                threads=1,
                hash_mb=sf_hash_mb,
            )

    def _effective_tactical_beta(self, pos: EvalPosition) -> float:
        if self.elo_tactical_max_beta <= 0.0 or pos.self_elo <= self.elo_tactical_floor:
            return 0.0
        span = max(1.0, 2800.0 - float(self.elo_tactical_floor))
        elo_frac = min(1.0, float(pos.self_elo - self.elo_tactical_floor) / span)
        if pos.self_clock_before is None:
            clk_frac = 1.0
        else:
            clk_frac = 0.25 + 0.75 * min(1.0, max(0.0, float(pos.self_clock_before)) / 30.0)
        return self.elo_tactical_max_beta * elo_frac * clk_frac

    def close(self) -> None:
        if self._sf is not None:
            self._sf.close()
            self._sf = None
        if hasattr(self.base_adapter, "close"):
            self.base_adapter.close()

    @staticmethod
    def _board_with_history(pos: EvalPosition, fallback: chess.Board) -> chess.Board:
        if not pos.moves_prefix:
            return fallback
        hist = chess.Board()
        try:
            for uci in pos.moves_prefix:
                hist.push_uci(uci)
            if hist.board_fen() == fallback.board_fen() and hist.turn == fallback.turn:
                return hist
        except ValueError:
            pass
        return fallback

    def _rerank_one(self, pos: EvalPosition, base_pred: Prediction) -> Prediction:
        if pos.target_resign or not base_pred.move_probs:
            return base_pred
        board = chess.Board(pos.fen)
        legal_count = sum(1 for _ in board.legal_moves)
        if legal_count == 0:
            return base_pred

        ordered = sorted(base_pred.move_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        tactical_beta = self._effective_tactical_beta(pos)
        eval_board = self._board_with_history(pos, board) if tactical_beta > 0.0 else board
        top_repeats = False
        if tactical_beta > 0.0 and eval_board.move_stack and ordered:
            try:
                eval_board.push_uci(ordered[0][0])
                top_repeats = eval_board.is_repetition(2)
            except ValueError:
                top_repeats = False
            else:
                eval_board.pop()

        fast_path_cut = max(self.fast_path_top1, 0.98) if tactical_beta > 0.0 else self.fast_path_top1
        if legal_count <= 2 or (not top_repeats and ordered and ordered[0][1] >= fast_path_cut):
            return base_pred

        sf_res = None
        if self._sf is not None:
            top_moves: list[str] = []
            cum = 0.0
            for m, p in ordered[: self.max_live_candidates]:
                top_moves.append(m)
                cum += float(p)
                if len(top_moves) >= self.min_candidates and cum >= self.dynamic_cand_cum_prob:
                    break
            sf_res = self._sf.evaluate(
                eval_board,
                top_moves,
                classify_blunders=bool(self.hpd_projector is not None),
                blunder_reply_nodes=self.blunder_reply_nodes,
            )

        ex = extract_candidate_features(pos, base_pred, sf_horizon_evals=sf_res, horizons=self.horizons)
        cand_feats, ctx_feats = apply_horizon_mask(ex.cand_feats, ex.ctx_feats, self.keep_horizons)
        prior_wdl_arr = (
            np.asarray(base_pred.wdl, dtype=np.float32)
            if base_pred.wdl is not None
            else np.array([0.33, 0.34, 0.33], dtype=np.float32)
        )

        if self._is_onnx_reranker:
            out = self.reranker.run_numpy(
                cand_feats[None, :, :],
                ex.cand_mask[None, :],
                ex.prior_probs[None, :].astype(np.float32),
                ctx_feats[None, :],
                style_vec=None if self.style_vec is None else self.style_vec[None, :],
                prior_wdl=prior_wdl_arr[None, :],
            )
            probs_k = out.probs[0]
            wdl_arr = out.wdl_probs[0]
            log_scale = float(out.log_scale[0])
            budget_logit = float(out.budget_frac_logit[0])
        else:
            import torch

            with torch.no_grad():
                cf_t = torch.from_numpy(cand_feats[None, :, :]).to(self.device)
                cm_t = torch.from_numpy(ex.cand_mask[None, :]).to(self.device)
                pr_t = torch.from_numpy(ex.prior_probs[None, :].astype(np.float32)).to(self.device)
                ctx_t = torch.from_numpy(ctx_feats[None, :]).to(self.device)
                sty_t = (
                    None
                    if self.style_vec is None
                    else torch.from_numpy(self.style_vec[None, :]).to(self.device)
                )
                pwdl_t = torch.from_numpy(prior_wdl_arr[None, :]).to(self.device)
                out = self.reranker(
                    cf_t,
                    cm_t,
                    pr_t,
                    ctx_t,
                    style_vec=sty_t,
                    prior_wdl=pwdl_t,
                )
                probs_k = out.probs[0].cpu().numpy()
                wdl_arr = out.wdl_probs[0].cpu().numpy()
                log_scale = float(out.log_scale[0].item())
                budget_logit = float(out.budget_frac_logit[0].item())

        n_valid = int(ex.cand_mask.sum())
        valid_moves = list(ex.candidate_moves[:n_valid])
        valid_probs = probs_k[:n_valid].astype(np.float64)

        if (
            self.hpd_projector is not None
            and ex.move_classes is not None
            and ex.cpls is not None
            and sf_res is not None
        ):
            wp_drops = {
                m: float(sf_res.annotations[m].wp_drop) if m in sf_res.annotations else 0.0
                for m in valid_moves
            }
            move_classes = {m: ex.move_classes[i] or "good" for i, m in enumerate(valid_moves)}
            cpls = {m: float(ex.cpls[i]) for i, m in enumerate(valid_moves)}
            piece_drops = {
                m: (ex.blunder_types is not None and ex.blunder_types[i] == "piece_drop")
                for i, m in enumerate(valid_moves)
            }
            phi = build_hpd_features(valid_moves, valid_probs, move_classes, wp_drops, cpls, piece_drops)
            valid_probs = self.hpd_projector.project_array(
                valid_probs,
                phi,
                elo_band=hpd_elo_band(pos.self_elo),
                speed_group=coarse_speed(pos.speed),
            )

        if tactical_beta > 0.0 and ex.cpls is not None and sf_res is not None:
            cpls_valid = ex.cpls[:n_valid].astype(np.float64).copy()
            if eval_board.move_stack:
                exp_wdl = float(wdl_arr[0]) + 0.5 * float(wdl_arr[1])
                best_cp = 0
                if sf_res.horizon_evals:
                    deep_cands = sf_res.horizon_evals[max(sf_res.horizon_evals)]
                    if deep_cands:
                        top_sf = deep_cands[0]
                        if top_sf.mate is not None:
                            best_cp = 10000 if top_sf.mate > 0 else -10000
                        elif top_sf.cp is not None:
                            best_cp = int(top_sf.cp)
                if exp_wdl >= 0.56 or best_cp >= 50:
                    for i, m in enumerate(valid_moves):
                        try:
                            eval_board.push_uci(m)
                            if eval_board.is_repetition(3):
                                cpls_valid[i] += 280.0
                            elif eval_board.is_repetition(2):
                                cpls_valid[i] += 120.0
                        except ValueError:
                            pass
                        else:
                            eval_board.pop()
            cpls_valid = np.clip(cpls_valid, 0.0, 600.0)
            logits = np.log(np.maximum(valid_probs, 1e-12)) - tactical_beta * cpls_valid
            logits -= float(np.max(logits))
            weights = np.exp(logits)
            w_sum = float(np.sum(weights))
            if w_sum > 0.0 and np.isfinite(w_sum):
                valid_probs = weights / w_sum

        top_set = set(valid_moves)
        tail_mass = sum(p for m, p in base_pred.move_probs.items() if m not in top_set)
        scale_top = max(0.0, 1.0 - tail_mass)
        merged: dict[str, float] = {}
        for m, p in zip(valid_moves, valid_probs, strict=True):
            merged[m] = float(p) * scale_top
        for m, p in base_pred.move_probs.items():
            if m not in top_set:
                merged[m] = float(p)
        move_probs = normalize_legal_probs(board, merged)

        wdl_out: tuple[float, float, float] | None = (
            (float(wdl_arr[0]), float(wdl_arr[1]), float(wdl_arr[2]))
            if base_pred.wdl is not None
            else None
        )
        think_out = base_pred.think_s
        if think_out is not None and pos.self_clock_before is not None:
            think_out = float(
                bounded_think_time_scalar(
                    float(think_out),
                    log_scale,
                    budget_logit,
                    float(pos.self_clock_before),
                    int(pos.tc_inc),
                )
            )
        return Prediction(
            move_probs=move_probs,
            wdl=wdl_out,
            think_s=think_out,
            resign_prob=base_pred.resign_prob,
        )

    def predict(self, pos: EvalPosition) -> Prediction:
        base_pred = self.base_adapter.predict(pos)
        return self._rerank_one(pos, base_pred)

    def predict_batch(self, positions: list[EvalPosition]) -> list[Prediction]:
        base_preds = self.base_adapter.predict_batch(positions)
        return [self._rerank_one(p, bp) for p, bp in zip(positions, base_preds, strict=True)]
