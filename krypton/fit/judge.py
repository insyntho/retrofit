"""Log-scale BIC + AICc Regularized T2L Ride Scorer (Schwarz 1978, Rissanen 1978, Hurvich & Tsai 1989)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.fit.fitter import FitResult
from krypton.sense.rail import Rail, build_rail
from krypton.sense.t2l import Trace, ride


@dataclass
class JudgeScore:
    fit: FitResult
    score: float
    e_obs_ride: float
    e_dense_rail: float
    k_honest: int
    n_knots: int
    over_cap: bool


def _trace_rms_gap(tr_ref: Trace, tr_cand: Trace) -> float:
    """Normalized RMS gap across all 4 T2L channels relative to reference trace peaks."""
    gaps = []
    for name, floor in (("moment", 1e-2), ("sway", 1.0), ("tension", 1e-2), ("motor", 0.1)):
        a = getattr(tr_ref, name)
        b = getattr(tr_cand, name)
        scale = max(float(np.abs(a).max()), floor)
        gaps.append(float(np.mean(((a - b) / scale) ** 2)))
    return float(np.sqrt(np.mean(gaps)))


def score_candidate(
    fit: FitResult,
    rail_data: Rail,
    trace_data: Trace,
    *,
    w_dense: float = 0.15,
    w_ride: float = 0.02,
    eps0: float = 1e-3,
    lam_bic: float = 0.35,
    lam_aicc: float = 0.15,
    lam_concat: float = 0.15,
) -> JudgeScore:
    """Compute log-scale BIC + AICc score anchored on dot_rmse + rail + T2L ride gap.

    Second-derivative T2L curvature gap (e_obs) is O(10x) noisier than dot_rmse on a cubic
    spline, so weighting e_obs^2 by w_ride=0.02 prevents it from drowning out dot_rmse^2
    while still penalizing wrong-curvature excursions (like ln(sin) cusps vs exp(sin) peaks).
    """
    n = len(rail_data.t_dots)
    k = fit.k_honest
    n_knots = fit.ast.concat_count()

    # Observation-model T2L ride gap: build rail through candidate's dot predictions, ride it
    try:
        rail_obs = build_rail(
            rail_data.t_dots,
            fit.y_dots_hat,
            n=len(rail_data.s),
            y_span_override=1.0,
        )
        tr_obs = ride(rail_obs)
        e_obs = _trace_rms_gap(trace_data, tr_obs)
    except Exception:
        e_obs = 10.0

    e_dot = float(fit.dot_rmse)
    e_dense = float(fit.rail_rmse)
    over_cap = k >= max(n - 1, 2)

    data_term = float(np.log(e_dot**2 + w_dense * (e_dense**2) + w_ride * (e_obs**2) + eps0**2))
    bic_pen = lam_bic * k * (np.log(max(n, 2)) / max(n, 2))
    aicc_pen = lam_aicc * (k / max(n - k - 1, 0.5))
    concat_pen = lam_concat * n_knots
    cap_pen = 5.0 if over_cap else 0.0
    sat_pen = 3.0 if fit.saturated else 0.0

    total = data_term + bic_pen + aicc_pen + concat_pen + cap_pen + sat_pen
    return JudgeScore(
        fit=fit,
        score=float(total),
        e_obs_ride=e_obs,
        e_dense_rail=e_dense,
        k_honest=k,
        n_knots=n_knots,
        over_cap=over_cap,
    )


def select_best(
    fits: list[FitResult],
    rail_data: Rail,
    trace_data: Trace,
) -> list[JudgeScore]:
    """Score and rank all fitted beam candidates (lowest score wins)."""
    scored = [score_candidate(f, rail_data, trace_data) for f in fits]
    scored.sort(key=lambda s: s.score)
    return scored
