from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from ponder.eval.forensics import MOVE_CLASSES

HPD_FEAT_DIM = 10
HPD_FEATURE_NAMES: tuple[str, ...] = (
    "is_best",
    "is_excellent",
    "is_good",
    "is_inaccuracy",
    "is_mistake",
    "is_blunder",
    "is_piece_drop",
    "wp_drop",
    "cpl_scaled",
    "log_q_centered",
)

_CLASS_INDEX: dict[str, int] = {cls: idx for idx, cls in enumerate(MOVE_CLASSES)}
_LOG_Q_FEATURE_FLOOR = 1e-9
_LOG_Q_LOGIT_FLOOR = 1e-12
_MIN_TEMP_SHIFT = -0.75
_NEG_INF = -1e30


@dataclass(slots=True, frozen=True)
class HpdSample:
    move_ucis: tuple[str, ...]
    prior_probs: np.ndarray
    features: np.ndarray
    target_idx: int
    elo_band: str = "global"
    speed_group: str = "global"

    def __post_init__(self) -> None:
        k = len(self.move_ucis)
        if k == 0:
            raise ValueError("HpdSample must contain at least one legal move")
        if self.prior_probs.shape != (k,):
            raise ValueError(
                f"prior_probs shape {self.prior_probs.shape} != expected ({k},)"
            )
        if self.features.shape != (k, HPD_FEAT_DIM):
            raise ValueError(
                f"features shape {self.features.shape} != expected ({k}, {HPD_FEAT_DIM})"
            )
        if not (0 <= self.target_idx < k):
            raise ValueError(f"target_idx {self.target_idx} out of range [0, {k})")


@dataclass(slots=True, frozen=True)
class HpdFitMetrics:
    n_samples: int
    nll_before: float
    nll_after: float
    class_l1_before: float
    class_l1_after: float
    mhpd_before_pp: float
    mhpd_after_pp: float
    kl_mean: float
    converged: bool

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "n_samples": self.n_samples,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "class_l1_before": self.class_l1_before,
            "class_l1_after": self.class_l1_after,
            "mhpd_before_pp": self.mhpd_before_pp,
            "mhpd_after_pp": self.mhpd_after_pp,
            "kl_mean": self.kl_mean,
            "converged": self.converged,
        }


def build_hpd_features(
    move_ucis: Sequence[str],
    prior_probs: Sequence[float] | np.ndarray,
    move_classes: Mapping[str, str],
    wp_drops: Mapping[str, float],
    cpls: Mapping[str, float],
    piece_drops: Mapping[str, bool] | None = None,
) -> np.ndarray:
    """Build the R^10 HPD projection feature matrix for a position's legal moves."""
    k = len(move_ucis)
    if k == 0:
        raise ValueError("move_ucis must not be empty")
    q = np.asarray(prior_probs, dtype=np.float64)
    if q.shape != (k,):
        raise ValueError(f"prior_probs shape {q.shape} != ({k},)")
    q_sum = float(q.sum())
    if not math.isfinite(q_sum) or q_sum <= 0.0:
        raise ValueError("prior_probs must have positive finite sum")
    q = np.maximum(q, 0.0) / q_sum

    log_q = np.log(np.maximum(q, _LOG_Q_FEATURE_FLOOR))
    mean_log_q = float(np.dot(q, log_q))
    log_q_centered = log_q - mean_log_q

    feats = np.zeros((k, HPD_FEAT_DIM), dtype=np.float64)
    for idx, uci in enumerate(move_ucis):
        cls = move_classes.get(uci)
        if cls is None or cls not in _CLASS_INDEX:
            raise ValueError(f"missing or unknown move class {cls!r} for move {uci!r}")
        feats[idx, _CLASS_INDEX[cls]] = 1.0
        if piece_drops is not None and piece_drops.get(uci, False):
            feats[idx, 6] = 1.0
        feats[idx, 7] = max(0.0, float(wp_drops[uci]))
        feats[idx, 8] = min(max(0.0, float(cpls[uci])), 1000.0) / 500.0
        feats[idx, 9] = log_q_centered[idx]
    return feats


def _pack_samples(
    samples: Sequence[HpdSample],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(samples)
    k_max = max(len(s.move_ucis) for s in samples)
    q_pad = np.zeros((n, k_max), dtype=np.float64)
    log_q_pad = np.full((n, k_max), _NEG_INF, dtype=np.float64)
    phi_pad = np.zeros((n, k_max, HPD_FEAT_DIM), dtype=np.float64)
    valid = np.zeros((n, k_max), dtype=bool)
    targets = np.empty(n, dtype=np.int64)

    for i, sample in enumerate(samples):
        k = len(sample.move_ucis)
        q = np.asarray(sample.prior_probs, dtype=np.float64)
        q = np.maximum(q, 0.0)
        q = q / float(q.sum())
        q_pad[i, :k] = q
        log_q_pad[i, :k] = np.log(np.maximum(q, _LOG_Q_LOGIT_FLOOR))
        phi_pad[i, :k, :] = sample.features
        valid[i, :k] = True
        targets[i] = sample.target_idx
    return q_pad, log_q_pad, phi_pad, valid, targets


def _softmax_packed(
    log_q_pad: np.ndarray,
    phi_pad: np.ndarray,
    valid: np.ndarray,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_tilt = np.einsum("nkd,d->nk", phi_pad, theta)
    logits = np.where(valid, log_q_pad + raw_tilt, _NEG_INF)
    max_l = logits.max(axis=1, keepdims=True)
    exp_l = np.where(valid, np.exp(logits - max_l), 0.0)
    z = exp_l.sum(axis=1, keepdims=True)
    log_z = max_l[:, 0] + np.log(z[:, 0])
    probs = exp_l / z
    return probs, log_z, raw_tilt


def _objective_and_grad(
    theta: np.ndarray,
    log_q_pad: np.ndarray,
    phi_pad: np.ndarray,
    valid: np.ndarray,
    targets: np.ndarray,
    phi_target: np.ndarray,
    *,
    l2_reg: float,
    w_hpd: float,
    alpha: float,
    hpd_tau: float,
    prior_theta: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    n = targets.shape[0]
    probs, log_z, _ = _softmax_packed(log_q_pad, phi_pad, valid, theta)

    # Convex dual of min_p KL(p || q) s.t. E_p[phi] = E_human[phi]; equals NLL(p) - NLL(q).
    target_tilt = phi_target @ theta
    dual_loss = float(np.mean(log_z - target_tilt))
    exp_phi = np.einsum("nk,nkd->nd", probs, phi_pad)
    grad = np.mean(exp_phi - phi_target, axis=0)

    diff = theta if prior_theta is None else (theta - prior_theta)
    reg_loss = 0.5 * l2_reg * float(np.dot(diff, diff))
    grad = grad + l2_reg * diff

    if w_hpd <= 0.0:
        return dual_loss + reg_loss, grad

    # Smooth HPD-alpha coverage residual with exact chain-rule gradient between rank swaps.
    order = np.argsort(-probs, axis=1, kind="mergesort")
    p_ord = np.take_along_axis(probs, order, axis=1)
    valid_ord = np.take_along_axis(valid, order, axis=1)
    prefix = np.cumsum(p_ord, axis=1) - p_ord

    u = np.clip((alpha - prefix) / hpd_tau, -40.0, 40.0)
    g = np.where(valid_ord, 1.0 / (1.0 + np.exp(-u)), 0.0)
    dg_ds = np.where(valid_ord, -(1.0 / hpd_tau) * g * (1.0 - g), 0.0)

    is_target_ord = order == targets[:, None]
    g_target = (g * is_target_ord).sum(axis=1)
    exp_cov = (p_ord * g).sum(axis=1)
    residual = g_target - exp_cov
    r_bar = float(np.mean(residual))

    hpd_loss = w_hpd * (r_bar * r_bar)

    w = (is_target_ord.astype(np.float64) - p_ord) * dg_ds
    rev_cum = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
    suffix_w = rev_cum - w
    dr_dp_ord = np.where(valid_ord, -g + suffix_w, 0.0)

    dot = (p_ord * dr_dp_ord).sum(axis=1, keepdims=True)
    dr_dz_ord = p_ord * (dr_dp_ord - dot)
    phi_ord = np.take_along_axis(phi_pad, order[:, :, None], axis=1)
    grad_r_bar = np.einsum("nk,nkd->d", dr_dz_ord, phi_ord) / float(n)
    grad = grad + (2.0 * w_hpd * r_bar) * grad_r_bar

    return dual_loss + reg_loss + hpd_loss, grad


def evaluate_packed(
    q_pad: np.ndarray,
    log_q_pad: np.ndarray,
    phi_pad: np.ndarray,
    valid: np.ndarray,
    targets: np.ndarray,
    theta: np.ndarray,
    *,
    alpha: float = 0.80,
) -> tuple[float, float, float, float]:
    """Return (mean_nll, class_l1_pp, signed_mhpd_pp, mean_kl_p_q) for exact evaluation."""
    n = targets.shape[0]
    probs, _, _ = _softmax_packed(log_q_pad, phi_pad, valid, theta)
    rows = np.arange(n)
    p_target = np.maximum(probs[rows, targets], _LOG_Q_LOGIT_FLOOR)
    mean_nll = float(-np.mean(np.log(p_target)))

    human_class_dist = np.mean(phi_pad[rows, targets, :6], axis=0)
    model_class_dist = np.mean(np.einsum("nk,nkc->nc", probs, phi_pad[:, :, :6]), axis=0)
    class_l1_pp = 100.0 * float(np.sum(np.abs(human_class_dist - model_class_dist)))

    order = np.argsort(-probs, axis=1, kind="mergesort")
    p_ord = np.take_along_axis(probs, order, axis=1)
    valid_ord = np.take_along_axis(valid, order, axis=1)
    prefix = np.cumsum(p_ord, axis=1) - p_ord
    in_shell = valid_ord & (prefix < alpha - 1e-12)
    is_target_ord = order == targets[:, None]
    emp_cov = float(np.mean((in_shell & is_target_ord).any(axis=1)))
    exp_cov = float(np.mean(np.where(in_shell, p_ord, 0.0).sum(axis=1)))
    signed_mhpd_pp = 100.0 * (emp_cov - exp_cov)

    safe_p = np.where(valid, np.maximum(probs, _LOG_Q_LOGIT_FLOOR), 1.0)
    safe_q = np.where(valid, np.maximum(q_pad, _LOG_Q_LOGIT_FLOOR), 1.0)
    kl_terms = np.where(valid & (probs > 0.0), probs * (np.log(safe_p) - np.log(safe_q)), 0.0)
    mean_kl = float(np.mean(kl_terms.sum(axis=1)))

    return mean_nll, class_l1_pp, signed_mhpd_pp, mean_kl


class HpdInfoProjector:
    """Convex 10-parameter HPD-preserving Information Projection per (elo_band, speed_group)."""

    def __init__(
        self,
        *,
        alpha: float = 0.80,
        l2_reg: float = 1e-3,
        w_hpd: float = 10.0,
        hpd_tau: float = 0.02,
        max_theta: float = 3.0,
        min_cohort_samples: int = 50,
        nll_guard_tol: float = 1e-4,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
        if l2_reg < 0.0:
            raise ValueError(f"l2_reg must be >= 0, got {l2_reg}")
        if w_hpd < 0.0:
            raise ValueError(f"w_hpd must be >= 0, got {w_hpd}")
        if hpd_tau <= 0.0:
            raise ValueError(f"hpd_tau must be > 0, got {hpd_tau}")
        if max_theta <= 0.0:
            raise ValueError(f"max_theta must be > 0, got {max_theta}")
        if min_cohort_samples < 1:
            raise ValueError(f"min_cohort_samples must be >= 1, got {min_cohort_samples}")

        self.alpha = float(alpha)
        self.l2_reg = float(l2_reg)
        self.w_hpd = float(w_hpd)
        self.hpd_tau = float(hpd_tau)
        self.max_theta = float(max_theta)
        self.min_cohort_samples = int(min_cohort_samples)
        self.nll_guard_tol = float(nll_guard_tol)

        self.global_theta = np.zeros(HPD_FEAT_DIM, dtype=np.float64)
        self.cohort_thetas: dict[tuple[str, str], np.ndarray] = {}
        self.cohort_metrics: dict[str, dict[str, int | float | bool]] = {}

    def _bounds(self) -> list[tuple[float, float]]:
        bounds = [(-self.max_theta, self.max_theta)] * (HPD_FEAT_DIM - 1)
        # Keep effective temperature (1 + theta[9]) strictly positive so ranking never inverts.
        bounds.append((max(-self.max_theta, _MIN_TEMP_SHIFT), self.max_theta))
        return bounds

    def get_theta(
        self,
        elo_band: str | None = None,
        speed_group: str | None = None,
    ) -> np.ndarray:
        if elo_band is not None and speed_group is not None:
            found = self.cohort_thetas.get((elo_band, speed_group))
            if found is not None:
                return found.copy()
        return self.global_theta.copy()

    def project_array(
        self,
        prior_probs: Sequence[float] | np.ndarray,
        features: np.ndarray,
        *,
        elo_band: str | None = None,
        speed_group: str | None = None,
        theta: np.ndarray | None = None,
    ) -> np.ndarray:
        q = np.asarray(prior_probs, dtype=np.float64)
        phi = np.asarray(features, dtype=np.float64)
        if q.ndim != 1:
            raise ValueError(f"prior_probs must be 1D, got shape {q.shape}")
        if phi.shape != (q.shape[0], HPD_FEAT_DIM):
            raise ValueError(f"features shape {phi.shape} != ({q.shape[0]}, {HPD_FEAT_DIM})")

        th = self.get_theta(elo_band, speed_group) if theta is None else np.asarray(theta, dtype=np.float64)
        if th.shape != (HPD_FEAT_DIM,):
            raise ValueError(f"theta shape {th.shape} != ({HPD_FEAT_DIM},)")

        q_sum = float(q.sum())
        if not math.isfinite(q_sum) or q_sum <= 0.0:
            raise ValueError("prior_probs must have positive finite sum")
        q_norm = np.maximum(q, 0.0) / q_sum

        logits = np.log(np.maximum(q_norm, _LOG_Q_LOGIT_FLOOR)) + phi @ th
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        return exp_l / float(exp_l.sum())

    def project_probs(
        self,
        move_ucis: Sequence[str],
        prior_probs: Sequence[float] | np.ndarray,
        features: np.ndarray,
        *,
        elo_band: str | None = None,
        speed_group: str | None = None,
    ) -> dict[str, float]:
        probs = self.project_array(
            prior_probs,
            features,
            elo_band=elo_band,
            speed_group=speed_group,
        )
        return {uci: float(p) for uci, p in zip(move_ucis, probs, strict=True)}

    def fit_theta(
        self,
        samples: Sequence[HpdSample],
        *,
        init_theta: np.ndarray | None = None,
        prior_theta: np.ndarray | None = None,
    ) -> tuple[np.ndarray, HpdFitMetrics]:
        if not samples:
            raise ValueError("cannot fit HpdInfoProjector on empty samples")

        q_pad, log_q_pad, phi_pad, valid, targets = _pack_samples(samples)
        rows = np.arange(len(samples))
        phi_target = phi_pad[rows, targets, :]
        bounds = self._bounds()

        zero = np.zeros(HPD_FEAT_DIM, dtype=np.float64)
        nll0, l1_0, mhpd0, _ = evaluate_packed(
            q_pad, log_q_pad, phi_pad, valid, targets, zero, alpha=self.alpha
        )

        x0 = zero if init_theta is None else np.clip(
            np.asarray(init_theta, dtype=np.float64),
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )

        def _obj_ip(th: np.ndarray) -> tuple[float, np.ndarray]:
            return _objective_and_grad(
                th,
                log_q_pad,
                phi_pad,
                valid,
                targets,
                phi_target,
                l2_reg=self.l2_reg,
                w_hpd=0.0,
                alpha=self.alpha,
                hpd_tau=self.hpd_tau,
                prior_theta=prior_theta,
            )

        # Stage 1: pure convex I-projection gives a unique global minimum with NLL(p) <= NLL(q).
        res_ip = minimize(
            _obj_ip,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
        )
        theta_ip = np.asarray(res_ip.x, dtype=np.float64)
        best_theta = theta_ip
        converged = bool(res_ip.success)

        if self.w_hpd > 0.0:
            def _obj_hpd(th: np.ndarray) -> tuple[float, np.ndarray]:
                return _objective_and_grad(
                    th,
                    log_q_pad,
                    phi_pad,
                    valid,
                    targets,
                    phi_target,
                    l2_reg=self.l2_reg,
                    w_hpd=self.w_hpd,
                    alpha=self.alpha,
                    hpd_tau=self.hpd_tau,
                    prior_theta=prior_theta,
                )

            res_hpd = minimize(
                _obj_hpd,
                theta_ip,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
            )
            theta_hpd = np.asarray(res_hpd.x, dtype=np.float64)
            nll_hpd, _, _, _ = evaluate_packed(
                q_pad, log_q_pad, phi_pad, valid, targets, theta_hpd, alpha=self.alpha
            )
            if nll_hpd <= nll0 + self.nll_guard_tol:
                best_theta = theta_hpd
            else:
                # Line-search back toward the pure convex solution so NLL never degrades.
                lo, hi = 0.0, 1.0
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    cand = (1.0 - mid) * theta_ip + mid * theta_hpd
                    cand_nll, _, _, _ = evaluate_packed(
                        q_pad, log_q_pad, phi_pad, valid, targets, cand, alpha=self.alpha
                    )
                    if cand_nll <= nll0 + self.nll_guard_tol:
                        lo = mid
                    else:
                        hi = mid
                best_theta = (1.0 - lo) * theta_ip + lo * theta_hpd
            converged = bool(res_ip.success and res_hpd.success)

        nll1, l1_1, mhpd1, kl1 = evaluate_packed(
            q_pad, log_q_pad, phi_pad, valid, targets, best_theta, alpha=self.alpha
        )
        metrics = HpdFitMetrics(
            n_samples=len(samples),
            nll_before=nll0,
            nll_after=nll1,
            class_l1_before=l1_0,
            class_l1_after=l1_1,
            mhpd_before_pp=mhpd0,
            mhpd_after_pp=mhpd1,
            kl_mean=kl1,
            converged=converged,
        )
        return best_theta, metrics

    def fit(self, samples: Sequence[HpdSample]) -> dict[str, HpdFitMetrics]:
        if not samples:
            raise ValueError("samples must not be empty")

        global_theta, global_metrics = self.fit_theta(samples)
        self.global_theta = global_theta
        self.cohort_thetas = {}
        self.cohort_metrics = {"global": global_metrics.to_dict()}
        results: dict[str, HpdFitMetrics] = {"global": global_metrics}

        by_cohort: dict[tuple[str, str], list[HpdSample]] = defaultdict(list)
        for sample in samples:
            by_cohort[(sample.elo_band, sample.speed_group)].append(sample)

        for key in sorted(by_cohort.keys()):
            cohort_samples = by_cohort[key]
            if len(cohort_samples) < self.min_cohort_samples:
                continue
            th, met = self.fit_theta(
                cohort_samples,
                init_theta=global_theta,
                prior_theta=global_theta,
            )
            self.cohort_thetas[key] = th
            label = f"{key[0]}|{key[1]}"
            self.cohort_metrics[label] = met.to_dict()
            results[label] = met

        return results

    def evaluate(
        self,
        samples: Sequence[HpdSample],
    ) -> HpdFitMetrics:
        if not samples:
            raise ValueError("samples must not be empty")

        n = len(samples)
        nll_before_sum = 0.0
        nll_after_sum = 0.0
        kl_sum = 0.0
        human_cls = np.zeros(6, dtype=np.float64)
        model_cls_before = np.zeros(6, dtype=np.float64)
        model_cls_after = np.zeros(6, dtype=np.float64)
        emp_before = 0.0
        exp_before = 0.0
        emp_after = 0.0
        exp_after = 0.0

        def _hpd_hit_and_exp(probs: np.ndarray, target_idx: int) -> tuple[float, float]:
            order = np.argsort(-probs, kind="mergesort")
            mass = 0.0
            hit = 0.0
            for idx in order:
                mass += float(probs[idx])
                if int(idx) == target_idx:
                    hit = 1.0
                if mass >= self.alpha - 1e-12:
                    break
            return hit, mass

        for s in samples:
            q = np.asarray(s.prior_probs, dtype=np.float64)
            q = np.maximum(q, 0.0)
            q = q / float(q.sum())
            p = self.project_array(
                q,
                s.features,
                elo_band=s.elo_band,
                speed_group=s.speed_group,
            )

            nll_before_sum += -math.log(max(float(q[s.target_idx]), _LOG_Q_LOGIT_FLOOR))
            nll_after_sum += -math.log(max(float(p[s.target_idx]), _LOG_Q_LOGIT_FLOOR))

            mask = p > 0.0
            kl_sum += float(
                np.sum(
                    p[mask]
                    * (
                        np.log(np.maximum(p[mask], _LOG_Q_LOGIT_FLOOR))
                        - np.log(np.maximum(q[mask], _LOG_Q_LOGIT_FLOOR))
                    )
                )
            )

            human_cls += s.features[s.target_idx, :6]
            model_cls_before += q @ s.features[:, :6]
            model_cls_after += p @ s.features[:, :6]

            hb, eb = _hpd_hit_and_exp(q, s.target_idx)
            ha, ea = _hpd_hit_and_exp(p, s.target_idx)
            emp_before += hb
            exp_before += eb
            emp_after += ha
            exp_after += ea

        inv_n = 1.0 / float(n)
        l1_before = 100.0 * float(np.sum(np.abs((human_cls - model_cls_before) * inv_n)))
        l1_after = 100.0 * float(np.sum(np.abs((human_cls - model_cls_after) * inv_n)))
        mhpd_before = 100.0 * (emp_before - exp_before) * inv_n
        mhpd_after = 100.0 * (emp_after - exp_after) * inv_n

        return HpdFitMetrics(
            n_samples=n,
            nll_before=nll_before_sum * inv_n,
            nll_after=nll_after_sum * inv_n,
            class_l1_before=l1_before,
            class_l1_after=l1_after,
            mhpd_before_pp=mhpd_before,
            mhpd_after_pp=mhpd_after,
            kl_mean=kl_sum * inv_n,
            converged=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "l2_reg": self.l2_reg,
            "w_hpd": self.w_hpd,
            "hpd_tau": self.hpd_tau,
            "max_theta": self.max_theta,
            "min_cohort_samples": self.min_cohort_samples,
            "nll_guard_tol": self.nll_guard_tol,
            "feature_names": list(HPD_FEATURE_NAMES),
            "global_theta": [float(x) for x in self.global_theta],
            "cohorts": {
                f"{elo}|{speed}": {
                    "elo_band": elo,
                    "speed_group": speed,
                    "theta": [float(x) for x in theta],
                }
                for (elo, speed), theta in sorted(self.cohort_thetas.items())
            },
            "metrics": dict(self.cohort_metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HpdInfoProjector:
        proj = cls(
            alpha=float(data.get("alpha", 0.80)),
            l2_reg=float(data.get("l2_reg", 1e-3)),
            w_hpd=float(data.get("w_hpd", 10.0)),
            hpd_tau=float(data.get("hpd_tau", 0.02)),
            max_theta=float(data.get("max_theta", 3.0)),
            min_cohort_samples=int(data.get("min_cohort_samples", 50)),
            nll_guard_tol=float(data.get("nll_guard_tol", 1e-4)),
        )
        g_theta = np.asarray(data["global_theta"], dtype=np.float64)
        if g_theta.shape != (HPD_FEAT_DIM,):
            raise ValueError(f"global_theta shape {g_theta.shape} != ({HPD_FEAT_DIM},)")
        proj.global_theta = g_theta

        for entry in data.get("cohorts", {}).values():
            key = (str(entry["elo_band"]), str(entry["speed_group"]))
            th = np.asarray(entry["theta"], dtype=np.float64)
            if th.shape != (HPD_FEAT_DIM,):
                raise ValueError(f"cohort {key} theta shape {th.shape} != ({HPD_FEAT_DIM},)")
            proj.cohort_thetas[key] = th

        proj.cohort_metrics = dict(data.get("metrics", {}))
        return proj

    def save_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def load_json(cls, path: str | Path) -> HpdInfoProjector:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
