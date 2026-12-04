"""Build the continuous smooth trajectory and Wald curvature z-scores from a TraceData."""

import numpy as np

from retrofit.trajectory.kalman import kalman_rts_smooth
from retrofit.trajectory.noise import fit_smoothing_params, initial_state_prior
from retrofit.types import FloatArray, TraceData, Trajectory

_FLOOR_TOL = -1e-4
_FLOOR_OBS_VAR_NORM = 1e-4
_LOG_U_FLOOR = 1e-3
_LOG_VALID_MIN_U = 0.02
_LOG_SIGMA_FLOOR = 0.01
_MIN_LOG_POINTS = 6
_MAX_NONNEG_PASSES = 2


def _merge_grids(
    tau_grid: FloatArray,
    tau_obs: FloatArray,
    u_obs: FloatArray,
    obs_vars_norm: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    merged_tau = np.unique(np.concatenate([tau_grid, tau_obs]))
    m = merged_tau.size
    merged_u = np.zeros(m, dtype=np.float64)
    merged_var = np.full(m, np.inf, dtype=np.float64)

    obs_idx = np.searchsorted(merged_tau, tau_obs)
    merged_u[obs_idx] = u_obs
    merged_var[obs_idx] = obs_vars_norm
    grid_idx = np.searchsorted(merged_tau, tau_grid)
    return merged_tau, merged_u, merged_var, grid_idx


def _smooth_log_curvature(
    tau_grid: FloatArray,
    trace: TraceData,
) -> tuple[FloatArray, FloatArray]:
    mask = trace.u_mean > _LOG_VALID_MIN_U
    if int(np.sum(mask)) < _MIN_LOG_POINTS:
        zeros = np.zeros_like(tau_grid)
        return zeros, zeros

    tau_l = trace.tau[mask]
    y_l = np.log(trace.u_mean[mask])
    counts_l = trace.obs_counts[mask]

    r_l, lam_l = fit_smoothing_params(tau_l, y_l, counts_l)
    q_l = lam_l * r_l
    r_l_eff = max(r_l, _LOG_SIGMA_FLOOR * _LOG_SIGMA_FLOOR)
    lam_l_eff = q_l / r_l_eff

    merged_tau, merged_u, merged_var, grid_idx = _merge_grids(
        tau_grid, tau_l, y_l, 1.0 / counts_l.astype(np.float64)
    )
    m0_l, c0_l = initial_state_prior(tau_l, y_l)
    means_l, _ = kalman_rts_smooth(merged_tau, merged_u, merged_var, lam_l, m0_l, c0_l)
    _, covs_l_eff = kalman_rts_smooth(merged_tau, merged_u, merged_var, lam_l_eff, m0_l, c0_l)

    d2u_log = means_l[grid_idx, 2]
    sigma_d2u_log = np.sqrt(np.maximum(r_l_eff * covs_l_eff[grid_idx, 2, 2], 1e-12))
    in_span = (tau_grid >= tau_l[0]) & (tau_grid <= tau_l[-1])

    d2u_log = np.where(in_span, d2u_log, 0.0)
    z_log = np.where(in_span, np.abs(d2u_log) / sigma_d2u_log, 0.0)
    return d2u_log, z_log


def build_trajectory(
    trace: TraceData,
    *,
    grid_size: int = 256,
    noise_std: float | None = None,
    sigma_floor: float = 0.01,
) -> Trajectory:
    """Smooth a sparse TraceData onto a continuous trajectory with uncertainty bands."""
    if grid_size < 32:
        raise ValueError(f"grid_size must be >= 32, got {grid_size}")

    fixed_var = (noise_std**2) if noise_std is not None else trace.replicate_var
    noise_var, lam = fit_smoothing_params(
        trace.tau,
        trace.u_mean,
        trace.obs_counts,
        fixed_noise_var=fixed_var,
    )
    roughness = lam * noise_var

    tau_grid = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    obs_vars_norm = 1.0 / trace.obs_counts.astype(np.float64)
    merged_tau, merged_u, merged_var, grid_idx = _merge_grids(
        tau_grid, trace.tau, trace.u_mean, obs_vars_norm
    )
    m0, c0 = initial_state_prior(trace.tau, trace.u_mean)

    means, covs = kalman_rts_smooth(merged_tau, merged_u, merged_var, lam, m0, c0)
    floor_mask = np.zeros(merged_tau.size, dtype=bool)
    constrained_u = merged_u
    constrained_var = merged_var
    for _ in range(_MAX_NONNEG_PASSES):
        u_grid_cur = means[grid_idx, 0]
        if float(np.min(u_grid_cur)) >= _FLOOR_TOL:
            break
        neg_grid = grid_idx[u_grid_cur < _FLOOR_TOL]
        unobserved = ~np.isfinite(merged_var)
        new_floor = np.zeros_like(floor_mask)
        new_floor[neg_grid] = True
        new_floor &= unobserved
        if not np.any(new_floor & ~floor_mask):
            break
        floor_mask |= new_floor
        constrained_u = np.where(floor_mask, 0.0, merged_u)
        constrained_var = np.where(floor_mask, _FLOOR_OBS_VAR_NORM, merged_var)
        means, covs = kalman_rts_smooth(merged_tau, constrained_u, constrained_var, lam, m0, c0)

    r_eff = max(noise_var, sigma_floor * sigma_floor)
    if r_eff > noise_var:
        lam_eff = roughness / r_eff
        _, covs_eff = kalman_rts_smooth(merged_tau, constrained_u, constrained_var, lam_eff, m0, c0)
    else:
        covs_eff = covs

    grid_means = means[grid_idx]
    grid_covs = covs[grid_idx]
    grid_covs_eff = covs_eff[grid_idx]

    u = np.maximum(grid_means[:, 0], 0.0)
    du = grid_means[:, 1]
    d2u = grid_means[:, 2]

    sigma_u = np.sqrt(np.maximum(noise_var * grid_covs[:, 0, 0], 1e-12))
    sigma_du = np.sqrt(np.maximum(r_eff * grid_covs_eff[:, 1, 1], 1e-12))
    sigma_d2u = np.sqrt(np.maximum(r_eff * grid_covs_eff[:, 2, 2], 1e-12))

    z_lin = np.abs(d2u) / sigma_d2u
    u_log = np.log(np.maximum(u, _LOG_U_FLOOR))
    d2u_log, z_log = _smooth_log_curvature(tau_grid, trace)

    return Trajectory(
        tau=tau_grid,
        u=u,
        du=du,
        d2u=d2u,
        sigma_u=sigma_u,
        sigma_du=sigma_du,
        sigma_d2u=sigma_d2u,
        u_log=u_log,
        d2u_log=d2u_log,
        z_lin=z_lin,
        z_log=z_log,
        noise_var=noise_var,
        roughness=roughness,
        trace=trace,
    )
