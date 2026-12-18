"""Stage II candidate scoring, finite-sample AICc/BIC ranking, and positivity verification.

ANTI-LEAKAGE GUARANTEE:
Scores every candidate strictly against raw measured dots ``(gauge.t_raw, gauge.y_raw)``
using ONLY the read-only ``SymbolicEstimate`` handoff from Stage I.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from lib.gauge import GaugeSlice
from lib.grammar import LINE, OP_ATOM
from src.flow.stage.numeric.fit import FitResult, fit_candidate
from src.flow.stage.symbolic.handoff import SymbolicEstimate

_POSITIVITY_TOL: float = -1e-4
_POSITIVITY_GRID_N: int = 256


@dataclass
class ScoredCandidate:
    """One Stage II verified candidate scored strictly on raw measured dots."""

    fit: FitResult
    stage1_class_rank: int
    stage1_score: float
    raw_rmse: float
    raw_nrmse: float
    aicc: float
    bic: float
    max_abs_err: float
    min_y_fitted: float
    is_positive: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate fit and raw-dot verification metrics to JSON-safe dict."""
        return {
            "tree": self.fit.tree,
            "skeleton": self.fit.skeleton,
            "ode_skeleton": self.fit.ode_skeleton,
            "autonomy": self.fit.autonomy,
            "tokens_per_regime": [list(seg) for seg in self.fit.tokens_per_regime],
            "kink_taus": list(self.fit.kink_taus),
            "fitted_equation": self.fit.fitted_equation,
            "params": self.fit.params_dict,
            "n_params": self.fit.n_params,
            "stage1_class_rank": self.stage1_class_rank,
            "stage1_score": self.stage1_score,
            "raw_sse": self.fit.raw_sse,
            "raw_rmse": self.raw_rmse,
            "raw_nrmse": self.raw_nrmse,
            "aicc": self.aicc,
            "bic": self.bic,
            "max_abs_err": self.max_abs_err,
            "min_y_fitted": self.min_y_fitted,
            "is_positive": self.is_positive,
            "success": self.fit.success,
        }


@dataclass
class VerificationResult:
    """Stage II numerical verification result over Stage I symbolic candidates."""

    ranked: list[ScoredCandidate]
    best: ScoredCandidate
    equivalence_verified: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize full Stage II verification result."""
        return {
            "stage": "stage2_numeric_verification",
            "equivalence_verified": self.equivalence_verified,
            "best": self.best.to_dict(),
            "ranked": [c.to_dict() for c in self.ranked],
        }


def _compute_aicc_bic(rss: float, n: int, p: int, y_scale: float) -> tuple[float, float]:
    """Compute finite-sample corrected AICc and BIC cleanly even when ``n <= p + 2``."""
    n_eff = max(int(n), 1)
    # 0.1% quantization floor stops overparameterized supersets from chasing rounding digits.
    quant_var = (1e-3 * max(y_scale, 1e-12)) ** 2
    mse = (rss / n_eff) + quant_var
    ll_term = n_eff * math.log(mse)
    aic = ll_term + 2.0 * p
    if n_eff > p + 1:
        aicc = aic + (2.0 * p * (p + 1)) / (n_eff - p - 1)
    else:
        # Smooth finite small-sample penalty preventing division by zero when n <= p + 1.
        aicc = aic + 2.0 * p * (p + 1) + 50.0 * (p + 2 - n_eff)
    bic = ll_term + p * math.log(max(n_eff, 2))
    return float(aicc), float(bic)


def _collect_stage1_candidates(
    handoff: SymbolicEstimate,
    max_candidates: int = 12,
) -> list[tuple[tuple[tuple[int, ...], ...], tuple[float, ...], int, float]]:
    """Collect unique symbolic candidates from Stage I equivalence classes."""
    seen: set[tuple[tuple[tuple[int, ...], ...], tuple[float, ...]]] = set()
    items: list[tuple[tuple[tuple[int, ...], ...], tuple[float, ...], int, float]] = []

    for eq_cls in handoff.equivalence_classes:
        rank = int(eq_cls["rank"])
        for member in eq_cls["members"]:
            tpr = tuple(tuple(int(tok) for tok in seg) for seg in member["tokens_per_regime"])
            kinks = tuple(float(k) for k in member.get("kink_taus", ()))
            key = (tpr, kinks)
            if key in seen:
                continue
            seen.add(key)
            items.append((tpr, kinks, rank, float(member.get("score", 0.0))))
            # Always keep every member of equivalence_classes[0]; cap later classes.
            if rank > 0 and len(items) >= max_candidates:
                return items

    if not items and handoff.top_candidates:
        for member in handoff.top_candidates[:max_candidates]:
            tpr = tuple(tuple(int(tok) for tok in seg) for seg in member["tokens_per_regime"])
            kinks = tuple(float(k) for k in member.get("kink_taus", ()))
            key = (tpr, kinks)
            if key in seen:
                continue
            seen.add(key)
            items.append(
                (
                    tpr,
                    kinks,
                    int(member.get("equivalence_class_rank", 0)),
                    float(member.get("score", 0.0)),
                )
            )

    if not items:
        items.append((((OP_ATOM, LINE),), (), -1, 0.0))

    return items


def verify_candidates(
    gauge: GaugeSlice,
    handoff: SymbolicEstimate,
    *,
    max_candidates: int = 12,
) -> VerificationResult:
    """Fit and rank Stage I candidates strictly on ``(gauge.t_raw, gauge.y_raw)``."""
    pool = _collect_stage1_candidates(handoff, max_candidates=max_candidates)
    t_dense = np.linspace(0.0, gauge.t_max, _POSITIVITY_GRID_N, dtype=np.float64)
    y_scale = max(gauge.y_max, 1e-12)
    pos_floor = _POSITIVITY_TOL * max(gauge.y_max, 1.0)

    scored: list[ScoredCandidate] = []
    for tpr, kinks, class_rank, s1_score in pool:
        fit = fit_candidate(gauge, tpr, kinks)
        y_pred_raw = fit.eval_fn(gauge.t_raw)
        max_abs_err = float(np.max(np.abs(y_pred_raw - gauge.y_raw)))
        aicc, bic = _compute_aicc_bic(fit.raw_sse, gauge.n_raw, fit.n_params, gauge.y_max)

        y_dense = fit.eval_fn(t_dense)
        min_y = float(np.min(y_dense)) if np.all(np.isfinite(y_dense)) else float("-inf")
        is_positive = bool(math.isfinite(min_y) and min_y >= pos_floor)

        scored.append(
            ScoredCandidate(
                fit=fit,
                stage1_class_rank=class_rank,
                stage1_score=s1_score,
                raw_rmse=fit.raw_rmse,
                raw_nrmse=fit.raw_nrmse,
                aicc=aicc,
                bic=bic,
                max_abs_err=max_abs_err,
                min_y_fitted=min_y,
                is_positive=is_positive,
            )
        )

    def _rank_key(c: ScoredCandidate) -> tuple[float, float, int]:
        if not math.isfinite(c.min_y_fitted):
            return (float("inf"), float("inf"), c.fit.n_params)
        neg_rel = max(0.0, -c.min_y_fitted / y_scale)
        # Penalize negative excursions proportionally so minor trough dips do not discard
        # exact mechanistic fits while large unphysical negative swings are pushed down.
        pos_penalty = 200.0 * neg_rel
        return (c.aicc + pos_penalty, c.raw_nrmse, c.fit.n_params)

    scored.sort(key=_rank_key)
    best = scored[0]
    equivalence_verified = bool(
        len(handoff.equivalence_classes) > 0 and best.stage1_class_rank == 0
    )
    return VerificationResult(
        ranked=scored,
        best=best,
        equivalence_verified=equivalence_verified,
    )
