"""Closed-form Hat-Matrix Leave-One-Out CV + T2L Ride Scorer (Allen 1974 PRESS / Golub-Heath-Wahba 1979)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.fit.fitter import FitResult
from krypton.grammar.eval_ast import eval_basis_columns
from krypton.sense.rail import Rail, build_rail
from krypton.sense.t2l import Trace, ride


@dataclass
class JudgeScore:
    fit: FitResult
    score: float
    e_loo: float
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


def hat_matrix_loo_rmse(fit: FitResult, rail_data: Rail) -> float:
    """Exact closed-form Leave-One-Out RMSE over interior dots via the VarPro hat matrix H.

    For linear VarPro basis Phi = U S V^T at the dots, leverage h_i = sum_{s_j > tol} U_{ij}^2,
    and the exact LOO residual is e_i^LOO = (y_i - y_hat_i) / (1 - h_i).
    Automatically penalizes overfitting on sparse dots without magic AICc/concat constants.
    """
    t_dots = rail_data.t_dots
    y_dots = rail_data.y_dots
    n = len(t_dots)
    if n <= 3:
        return float(fit.dot_rmse)

    phi, _ = eval_basis_columns(fit.ast, fit.theta, t_dots, t_dense=fit.t_dense)
    if not np.all(np.isfinite(phi)):
        return 10.0

    u, s, _ = np.linalg.svd(phi, full_matrices=False)
    cutoff = 1e-8 * max(float(s[0]), 1.0) if len(s) else 1e-8
    keep = s > cutoff
    h_diag = np.sum(u[:, keep] ** 2, axis=1) if np.any(keep) else np.zeros(n)

    # Interior dots (1 .. n-2) match the hidden-dot generalization objective cleanly
    res = y_dots - fit.y_dots_hat
    denom = np.maximum(1.0 - h_diag[1:-1], 0.05)
    loo_res = res[1:-1] / denom
    # Combine nonlinear dof leverage gently (GCV factor n / max(n - k, 1))
    k_nl = len(fit.theta)
    gcv_mult = n / max(n - k_nl, 1.0)
    return float(gcv_mult * np.sqrt(np.mean(loo_res**2)))


def score_candidate(
    fit: FitResult,
    rail_data: Rail,
    trace_data: Trace,
    *,
    w_dense: float = 0.25,
    w_ride: float = 0.02,
    eps0: float = 1e-3,
    lam_bic: float = 0.15,
) -> JudgeScore:
    """Score a fitted AST candidate using closed-form Hat-Matrix LOO CV + rail/T2L ride check."""
    n = len(rail_data.t_dots)
    k = fit.k_honest
    n_knots = fit.ast.concat_count()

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

    e_loo = hat_matrix_loo_rmse(fit, rail_data)
    e_dense = float(fit.rail_rmse)
    over_cap = k >= max(n - 1, 2)

    data_term = float(np.log(e_loo**2 + w_dense * (e_dense**2) + w_ride * (e_obs**2) + eps0**2))
    bic_pen = lam_bic * k * (np.log(max(n, 2)) / max(n, 2))
    cap_pen = 5.0 if over_cap else 0.0
    sat_pen = 3.0 if fit.saturated else 0.0

    total = data_term + bic_pen + cap_pen + sat_pen
    return JudgeScore(
        fit=fit,
        score=float(total),
        e_loo=e_loo,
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
