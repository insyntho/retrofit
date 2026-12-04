"""Noise and smoothing parameter estimation via Kalman marginal likelihood."""

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize_scalar

from retrofit.trajectory.kalman import kalman_filter_unit
from retrofit.types import FloatArray, IntArray

_LOG_LAM_BOUNDS = (-2.0, 22.0)
_MIN_NOISE_VAR = 1e-9
_WARMUP_PTS = 3


def initial_state_prior(tau: FloatArray, u_mean: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Estimate initial [u, u', u''] from the first three observations with a diffuse prior."""
    dt = tau[:3] - tau[0]
    coeffs = np.polyfit(dt, u_mean[:3], deg=2)
    m0 = np.array([coeffs[2], coeffs[1], 2.0 * coeffs[0]], dtype=np.float64)
    c0 = np.diag([1e2, 1e4, 1e6]).astype(np.float64)
    return m0, c0


def _minimize_global(obj: Callable[[float], float], bounds: tuple[float, float]) -> float:
    grid = np.linspace(bounds[0], bounds[1], 13, dtype=np.float64)
    vals = [obj(float(x)) for x in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(grid.size - 1, best_idx + 1)])
    opt = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 0.05})
    return float(opt.x)


def fit_smoothing_params(
    tau: FloatArray,
    u_mean: FloatArray,
    obs_counts: IntArray,
    fixed_noise_var: float | None = None,
) -> tuple[float, float]:
    """Estimate measurement noise variance r and smoothness ratio lam = q / r."""
    n = tau.size
    m0, c0 = initial_state_prior(tau, u_mean)
    obs_vars_norm = 1.0 / obs_counts.astype(np.float64)
    eff_n = max(n - _WARMUP_PTS, 1)

    if fixed_noise_var is not None:
        r_fixed = max(float(fixed_noise_var), _MIN_NOISE_VAR)

        def nll_known_r(log_lam: float) -> float:
            res = kalman_filter_unit(tau, u_mean, obs_vars_norm, float(np.exp(log_lam)), m0, c0)
            nu = res.innovations[_WARMUP_PTS:]
            s_norm = res.norm_innov_vars[_WARMUP_PTS:]
            s_abs = np.maximum(r_fixed * s_norm, 1e-18)
            return float(np.sum(np.log(s_abs) + (nu * nu) / s_abs))

        best_log_lam = _minimize_global(nll_known_r, _LOG_LAM_BOUNDS)
        return r_fixed, float(np.exp(best_log_lam))

    def profile_reml(log_lam: float) -> float:
        res = kalman_filter_unit(tau, u_mean, obs_vars_norm, float(np.exp(log_lam)), m0, c0)
        nu = res.innovations[_WARMUP_PTS:]
        s_norm = np.maximum(res.norm_innov_vars[_WARMUP_PTS:], 1e-15)
        r_hat = max(float(np.mean((nu * nu) / s_norm)), _MIN_NOISE_VAR)
        return float(eff_n * np.log(r_hat) + np.sum(np.log(s_norm)))

    best_lam = float(np.exp(_minimize_global(profile_reml, _LOG_LAM_BOUNDS)))
    res = kalman_filter_unit(tau, u_mean, obs_vars_norm, best_lam, m0, c0)
    nu = res.innovations[_WARMUP_PTS:]
    s_norm = np.maximum(res.norm_innov_vars[_WARMUP_PTS:], 1e-15)
    r_hat = max(float(np.mean((nu * nu) / s_norm)), _MIN_NOISE_VAR)
    return r_hat, best_lam
