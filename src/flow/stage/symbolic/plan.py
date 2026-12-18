"""Stage I fitter-free geometric experimental planner (Multi-Chart QBC + Optimal Recovery)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg
from scipy.interpolate import PchipInterpolator

from lib.gauge import GaugeSlice
from lib.object_field import LAM_GRID, AnalogObject
from src.flow.stage.symbolic.verify_algebra import VerifiedSymbolic

_CHART_MESH_M: int = 64
_CHART_RIDGE: float = 1e-9
_POSITIVE_FLOOR: float = 1e-4
_NYQUIST_GAP_FRAC: float = 0.25
_TARGET_VALLEY_HALFWIDTH: float = 0.05
_CI_Z: float = 1.96
_MIN_DOT_EXCLUSION: float = 0.02
_MIN_TARGET_SEPARATION: float = 0.08


@dataclass
class GeometricPlan:
    """Fitter-free geometric next-sample recommendations and blind-spot diagnostics."""

    t_next_candidates: list[dict[str, Any]]
    nyquist_warnings: list[dict[str, Any]]
    n_prony: int
    n_geom: int
    est_extra_n: int
    suggest_horizon_extension: bool
    t_horizon: float | None
    horizon_reason: str
    charts_used: tuple[str, ...]
    qbc_spread: np.ndarray
    acquisition: np.ndarray
    fill_dist_sq: np.ndarray


def _natural_smoothing_spline_1d(
    x_obs: np.ndarray,
    z_obs: np.ndarray,
    x_eval: np.ndarray,
    m: int = _CHART_MESH_M,
) -> np.ndarray:
    """Pure linear-algebra REML natural smoothing spline with linear tail extrapolation.

    Reproduces exact linear functions ``z = a + b * x`` to machine precision across
    both the interior and linear boundary extensions (exact geodesic on pure
    exponentials in ``(tau, ln y)`` and exact geodesic on power laws in
    ``(ln tau, ln y)``).
    """
    x0 = float(x_obs[0])
    x1 = float(x_obs[-1])
    span = x1 - x0
    if span <= 1e-12 or x_obs.size < 3:
        return np.full_like(x_eval, float(np.mean(z_obs)), dtype=np.float64)

    u_obs = np.clip((x_obs - x0) / span, 0.0, 1.0)
    h = 1.0 / (m - 1)
    n = u_obs.size

    # Linear hat basis matrix (N x M)
    psi = np.zeros((n, m), dtype=np.float64)
    pos = np.clip(u_obs / h, 0.0, float(m - 1))
    j = np.minimum(np.floor(pos).astype(np.int64), m - 2)
    frac = pos - j
    rows = np.arange(n, dtype=np.int64)
    psi[rows, j] = 1.0 - frac
    psi[rows, j + 1] = frac

    # 2nd-difference roughness precision Q = (1/h^3) H^T H
    h_mat = np.zeros((m - 2, m), dtype=np.float64)
    idx2 = np.arange(m - 2, dtype=np.int64)
    h_mat[idx2, idx2] = 1.0
    h_mat[idx2, idx2 + 1] = -2.0
    h_mat[idx2, idx2 + 2] = 1.0
    q_mat = (1.0 / (h**3)) * (h_mat.T @ h_mat)

    eye_m = np.eye(m, dtype=np.float64)
    w_mat = psi.T @ psi
    rhs = psi.T @ z_obs
    df = max(n - 2, 1)

    best_reml = float("inf")
    best_z = np.full(m, float(np.mean(z_obs)), dtype=np.float64)

    for lam in LAM_GRID:
        a_mat = w_mat + lam * q_mat + _CHART_RIDGE * eye_m
        try:
            chol = linalg.cholesky(a_mat, lower=True, check_finite=False)
        except linalg.LinAlgError:
            try:
                chol = linalg.cholesky(a_mat + 1e-6 * eye_m, lower=True, check_finite=False)
            except linalg.LinAlgError:
                continue
        z_hat = linalg.cho_solve((chol, True), rhs, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        res = psi @ z_hat - z_obs
        rss = float(np.dot(res, res))
        pen = float(lam * (z_hat @ (q_mat @ z_hat)))
        s2 = max((rss + pen) / df, 1e-12)
        reml = df * math.log(s2) + logdet - (m - 2) * math.log(lam)
        if reml < best_reml:
            best_reml = reml
            best_z = z_hat

    u_grid = np.linspace(0.0, 1.0, m, dtype=np.float64)
    u_q = (x_eval - x0) / span
    slope_lo = (best_z[1] - best_z[0]) / h
    slope_hi = (best_z[-1] - best_z[-2]) / h

    out = np.interp(np.clip(u_q, 0.0, 1.0), u_grid, best_z)
    lo_mask = u_q < 0.0
    hi_mask = u_q > 1.0
    if np.any(lo_mask):
        out[lo_mask] = best_z[0] + slope_lo * u_q[lo_mask]
    if np.any(hi_mask):
        out[hi_mask] = best_z[-1] + slope_hi * (u_q[hi_mask] - 1.0)
    return out


def _build_chart_committee(
    gauge: GaugeSlice,
    obj: AnalogObject,
) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """Construct the Multi-Chart Geometric Query-by-Committee curves on ``obj.grid``."""
    grid = obj.grid
    cap = max(2.5, float(np.max(obj.upper)) * 1.5)
    names: list[str] = []
    curves: list[np.ndarray] = []

    # 1. chi_lin: adaptive positive C^2 tension spline (AnalogObject.f)
    names.append("chi_lin")
    curves.append(np.asarray(obj.f, dtype=np.float64))

    # 2. chi_exp: linear-time log-value smoothing spline on strictly positive dots
    exp_mask = gauge.yn > _POSITIVE_FLOOR
    if int(np.sum(exp_mask)) >= 3:
        t_exp = gauge.tau[exp_mask]
        z_exp = np.log(gauge.yn[exp_mask])
        z_pred = _natural_smoothing_spline_1d(t_exp, z_exp, grid)
        chi_exp = np.clip(np.exp(np.clip(z_pred, -25.0, 5.0)), 0.0, cap)
        names.append("chi_exp")
        curves.append(chi_exp)

    # 3. chi_pow: log-log smoothing spline on strictly positive interior dots
    pow_mask = (gauge.tau > _POSITIVE_FLOOR) & (gauge.yn > _POSITIVE_FLOOR)
    if int(np.sum(pow_mask)) >= 3:
        x_pow = np.log(gauge.tau[pow_mask])
        z_pow = np.log(gauge.yn[pow_mask])
        tau_safe = np.maximum(grid, 1e-6)
        z_pred = _natural_smoothing_spline_1d(x_pow, z_pow, np.log(tau_safe))
        chi_pow = np.clip(np.exp(np.clip(z_pred, -25.0, 5.0)), 0.0, cap)
        if gauge.origin_anchored and z_pow[-1] >= z_pow[0]:
            chi_pow[0] = 0.0
        names.append("chi_pow")
        curves.append(chi_pow)

    # 4. chi_mon: monotone shape-preserving PCHIP interpolant
    pchip = PchipInterpolator(gauge.tau, gauge.yn, extrapolate=True)
    chi_mon = np.clip(np.asarray(pchip(grid), dtype=np.float64), 0.0, cap)
    names.append("chi_mon")
    curves.append(chi_mon)

    return tuple(names), curves


def plan_next_samples(
    gauge: GaugeSlice,
    obj: AnalogObject,
    verified: VerifiedSymbolic,
) -> GeometricPlan:
    """Compute next-sample targets, Nyquist warnings, extra-sample counts, and horizon advice."""
    grid = obj.grid
    charts_used, curves = _build_chart_committee(gauge, obj)
    stack = np.vstack(curves)
    qbc_spread = np.max(stack, axis=0) - np.min(stack, axis=0)

    # Sobolev W^{2, inf} Optimal Recovery fill-distance squared
    dist_to_dots = np.min(np.abs(grid[:, None] - gauge.tau[None, :]), axis=1)
    fill_dist_sq = dist_to_dots**2

    sigma = np.maximum(obj.sigma, 0.0)
    sigma_max = max(float(np.max(sigma)), 1e-6)
    valley_term = fill_dist_sq * (1.0 + 4.0 * sigma / sigma_max)
    qbc_term = 0.5 * qbc_spread
    acquisition = valley_term + qbc_term

    # Nyquist blind-spot warnings for any linear gap dt_i / t_max > 0.25
    nyquist_warnings: list[dict[str, Any]] = []
    if gauge.tau[0] > _NYQUIST_GAP_FRAC:
        gap_frac = float(gauge.tau[0])
        nyquist_warnings.append(
            {
                "tau_lo": 0.0,
                "tau_hi": float(gauge.tau[0]),
                "t_lo": 0.0,
                "t_hi": float(gauge.t[0]),
                "gap_fraction": gap_frac,
                "message": (
                    f"Initial blind-spot gap [0, {gauge.t[0]:.4g}] spans "
                    f"{100.0 * gap_frac:.1f}% of horizon (> 25%)."
                ),
            }
        )
    for i in range(gauge.n_total - 1):
        gap_frac = float(gauge.tau[i + 1] - gauge.tau[i])
        if gap_frac > _NYQUIST_GAP_FRAC:
            t_lo = float(gauge.t[i])
            t_hi = float(gauge.t[i + 1])
            nyquist_warnings.append(
                {
                    "tau_lo": float(gauge.tau[i]),
                    "tau_hi": float(gauge.tau[i + 1]),
                    "t_lo": t_lo,
                    "t_hi": t_hi,
                    "gap_fraction": gap_frac,
                    "message": (
                        f"Nyquist blind-spot gap [{t_lo:.4g}, {t_hi:.4g}] spans "
                        f"{100.0 * gap_frac:.1f}% of horizon (> 25%)."
                    ),
                }
            )

    # Mask away from existing dots within 0.02 so targets fall inside genuine gaps
    valid = (dist_to_dots >= _MIN_DOT_EXCLUSION) & (grid > 1e-6) & (grid < 1.0 - 1e-6)
    if not np.any(valid):
        valid = (dist_to_dots > 1e-4) & (grid > 1e-6) & (grid < 1.0 - 1e-6)
    if not np.any(valid):
        valid = np.ones(grid.size, dtype=bool)

    work_acq = np.where(valid, acquisition, -1.0)
    targets: list[dict[str, Any]] = []
    for sep in (_MIN_TARGET_SEPARATION, 0.04, 0.0):
        if len(targets) >= 3:
            break
        while len(targets) < 3:
            available = work_acq.copy()
            for chosen in targets:
                if sep > 0.0:
                    available[np.abs(grid - chosen["tau"]) < sep] = -1.0
                else:
                    available[np.abs(grid - chosen["tau"]) < 1e-6] = -1.0
            best_idx = int(np.argmax(available))
            if available[best_idx] < 0.0:
                break

            tau_star = float(grid[best_idx])
            t_star = float(gauge.to_t(tau_star))
            in_nyquist = any(w["tau_lo"] <= tau_star <= w["tau_hi"] for w in nyquist_warnings)
            if in_nyquist:
                reason = "Nyquist fill-distance gap > 25% & Valley uncertainty"
            elif float(qbc_term[best_idx]) >= float(valley_term[best_idx]):
                reason = "max Valley & multi-chart divergence"
            else:
                reason = "max Valley uncertainty & fill-distance gap"

            targets.append(
                {
                    "t": t_star,
                    "tau": tau_star,
                    "score": float(acquisition[best_idx]),
                    "sigma": float(sigma[best_idx]),
                    "qbc_spread": float(qbc_spread[best_idx]),
                    "reason": reason,
                }
            )

    # Prony algebraic minimum-sample deficit
    if verified.equivalence_classes and verified.equivalence_classes[0]["members"]:
        top_min_dots = int(verified.equivalence_classes[0]["members"][0]["min_dots"])
    else:
        top_min_dots = 4
    n_prony = max(0, top_min_dots - gauge.n_total)

    # Geometric IBM O(h^{3/2}) interval refinement estimate for 5% relative Valley half-width
    n_geom = 0
    for i in range(gauge.n_total - 1):
        lo_i = float(gauge.tau[i])
        hi_i = float(gauge.tau[i + 1])
        in_seg = (grid >= lo_i - 1e-12) & (grid <= hi_i + 1e-12)
        if not np.any(in_seg):
            continue
        half_w = float(np.max(_CI_Z * sigma[in_seg]))
        if half_w > _TARGET_VALLEY_HALFWIDTH:
            sub_intervals = math.ceil((half_w / _TARGET_VALLEY_HALFWIDTH) ** (2.0 / 3.0))
            n_geom += min(max(sub_intervals - 1, 1), 4)

    est_extra_n = max(n_prony, n_geom)

    if verified.extrapolation_bifurcation:
        suggest_horizon_extension = True
        t_horizon: float | None = float(1.5 * gauge.t_max)
        horizon_reason = verified.bifurcation_explanation
    else:
        suggest_horizon_extension = False
        t_horizon = None
        horizon_reason = ""

    return GeometricPlan(
        t_next_candidates=targets,
        nyquist_warnings=nyquist_warnings,
        n_prony=n_prony,
        n_geom=n_geom,
        est_extra_n=est_extra_n,
        suggest_horizon_extension=suggest_horizon_extension,
        t_horizon=t_horizon,
        horizon_reason=horizon_reason,
        charts_used=charts_used,
        qbc_spread=qbc_spread,
        acquisition=acquisition,
        fill_dist_sq=fill_dist_sq,
    )
