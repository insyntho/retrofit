"""Closed-form Hat-Matrix Leave-One-Out CV + T2L Ride Scorer (Allen 1974 PRESS / Golub-Heath-Wahba 1979)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.stage2.fitting.fitter import FitResult
from krypton.grammar.eval_ast import eval_basis_columns
from krypton.stage1.preprocess.rail import Rail, build_rail
from krypton.stage1.preprocess.t2l import Trace, ride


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


# ----------------------------------------------------------------------------------------------------------
# Weight-free judge for sparse dots: exact leave-one-out by REFITTING (not the hat-matrix shortcut, which
# ignores the nonlinear parameters). Each interior dot is dropped, the tree is refit on the rest (warm start
# from the full fit), and must predict the dropped dot. Score = RMS of those prediction errors. No weights,
# no rail, no spline: the only evidence is "does this tree predict dots it has not seen".
# ----------------------------------------------------------------------------------------------------------
def loo_stats(fit: FitResult, rail_data: Rail) -> dict:
    """Refit with each dot left out once. Returns (all in normalized y units, no weights):
    loo_int  RMS error predicting each held-out INTERIOR dot
    loo_all  same over ALL dots (endpoints = one-step extrapolation)
    jack     RMS movement of the dense curve on [0,1] when one dot is removed (between-dot instability)
    """
    from scipy.optimize import least_squares

    from krypton.stage2.fitting.fitter import _fit_bounds, dot_residual_fn
    from krypton.grammar.eval_ast import collect_param_specs, solve_varpro

    t, y = rail_data.t_dots, rail_data.y_dots
    n = len(t)
    td = fit.t_dense
    specs = collect_param_specs(fit.ast)
    with np.errstate(all="ignore"):
        phi_full, _ = eval_basis_columns(fit.ast, fit.theta, td, t_dense=td)
    f_full = phi_full @ fit.coefs
    errs, moves = np.full(n, 10.0), np.full(n, 10.0)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        th = fit.theta
        if len(specs):
            lo, hi = _fit_bounds(specs, t[m])
            lo, hi = np.minimum(lo, th), np.maximum(hi, th)
            try:
                with np.errstate(all="ignore"):
                    r = least_squares(dot_residual_fn(fit.ast, t[m], y[m], td), th, bounds=(lo, hi), max_nfev=100)
                th = r.x
            except Exception:
                pass
        with np.errstate(all="ignore"):
            phi, _ = eval_basis_columns(fit.ast, th, t[m], t_dense=td)
            c, _ = solve_varpro(phi, y[m])
            phi_i, _ = eval_basis_columns(fit.ast, th, t[i : i + 1], t_dense=td)
            p = float((phi_i @ c)[0])
            phi_d, _ = eval_basis_columns(fit.ast, th, td, t_dense=td)
            mv = float(np.sqrt(np.mean((phi_d @ c - f_full) ** 2)))
        if np.isfinite(p):
            errs[i] = min(abs(p - y[i]), 10.0)
        if np.isfinite(mv):
            moves[i] = min(mv, 10.0)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else float(fit.dot_rmse)  # noqa: E731
    return {"loo_int": rms(errs[1:-1]), "loo_all": rms(errs), "jack": rms(moves)}


JUDGE_VARIANTS = {
    "loo_int": lambda s: s["loo_int"],
    "loo_all": lambda s: s["loo_all"],
    "jack": lambda s: s["jack"],
    "loo_int+jack": lambda s: float(np.hypot(s["loo_int"], s["jack"])),
    "loo_all+jack": lambda s: float(np.hypot(s["loo_all"], s["jack"])),
}
# Chosen by krypton/eval/calibrate_judge.py on the CALIBRATION split (base_seed 777, never the eval split).
JUDGE_VARIANT = "loo_int"


def select_best_loo(fits: list[FitResult], rail_data: Rail, trace_data: Trace, variant: str | None = None) -> list[JudgeScore]:
    out = []
    key = JUDGE_VARIANTS[variant or JUDGE_VARIANT]
    for f in fits:
        st = loo_stats(f, rail_data)
        f.loo = st  # type: ignore[attr-defined]
        e = key(st)
        # Blind spot (proof: gallery/mathmaxx/s3_loo_blind.py): a tree with at least as many numbers as dots that
        # threads every dot gets leave-one-out = 0 exactly, because each warm-started fold never moves. That 0 says
        # nothing, so the tree can't be judged by the dots and is not allowed. Only the blind case is barred: an
        # exact tree with fewer numbers than dots also scores ~0 but its folds really predicted the held-out dot.
        blind = e < 1e-6 and f.k_honest >= len(rail_data.t_dots)
        bad = (not np.isfinite(e)) or f.saturated or blind
        out.append(JudgeScore(fit=f, score=float(e) if not bad else 1e3 + float(np.nan_to_num(e, nan=0.0)),
                              e_loo=e, e_obs_ride=float("nan"), e_dense_rail=float(f.rail_rmse),
                              k_honest=f.k_honest, n_knots=f.ast.concat_count(), over_cap=False))
    out.sort(key=lambda s: (round(s.score, 12), s.k_honest))
    return out
