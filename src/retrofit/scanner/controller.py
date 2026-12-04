"""T-head lookahead steering error and bidirectional Gustafsson PI car controller."""

import numpy as np

from retrofit.types import Breadcrumb, FloatArray, Trajectory

_FOV = 0.04
_KI = 0.3
_KP = 0.4
_H_MIN = 0.008
_H_MAX = 0.075
_H_INIT = 0.025
_ERR_FLOOR = 0.15
_ALPHA_SIGMA = 1.5
_Z_TOL = 1.96
_MIN_CRUMBS = 12
_MAX_CRUMBS = 80


def compute_lookahead_error(
    trajectory: Trajectory,
    *,
    forward: bool,
    fov: float = _FOV,
    alpha_sigma: float = _ALPHA_SIGMA,
) -> FloatArray:
    """Compute uncertainty-calibrated T-head steering error along the smooth trajectory."""
    tau = trajectory.tau
    theta = np.arctan(trajectory.du)
    tau_ahead = np.clip(tau + (fov if forward else -fov), 0.0, 1.0)
    theta_ahead = np.interp(tau_ahead, tau, theta)
    span = np.abs(tau_ahead - tau)

    near_edge = span < 1e-4
    safe_span = np.where(near_edge, 1.0, span)
    dtheta_rate = np.abs(theta_ahead - theta) / safe_span
    sigma_rate = trajectory.sigma_d2u / (1.0 + trajectory.du * trajectory.du)

    sigma_mid = 0.5 * (sigma_rate + np.interp(tau_ahead, tau, sigma_rate))
    z_fov = dtheta_rate / np.maximum(sigma_mid, 1e-6)
    z_fov = np.where(near_edge, trajectory.z_lin, z_fov)

    lin_gate = np.clip(trajectory.z_lin, 0.0, 1.0)
    combined = np.maximum(z_fov, lin_gate * 0.75 * trajectory.z_log)

    sigma_base = max(float(np.median(trajectory.sigma_u)), 0.01)
    gap_damping = 1.0 + alpha_sigma * (trajectory.sigma_u / sigma_base - 1.0)
    gap_damping = np.maximum(gap_damping, 1.0)
    return combined / (gap_damping * _Z_TOL)


def drive_gustafsson_pass(
    tau_grid: FloatArray,
    error_profile: FloatArray,
    *,
    forward: bool,
) -> tuple[FloatArray, FloatArray]:
    """Drive one car pass with Gustafsson PI step control and return (step_taus, step_sizes)."""
    pos = 0.0 if forward else 1.0
    end = 1.0 if forward else 0.0
    direction = 1.0 if forward else -1.0

    h = _H_INIT
    e_prev = 1.0
    taus: list[float] = []
    steps: list[float] = []

    while (pos < end - 1e-9) if forward else (pos > end + 1e-9):
        err = float(np.interp(pos, tau_grid, error_profile))
        e_curr = max(err, _ERR_FLOOR)

        h_next = h * (e_curr ** (-(_KI + _KP))) * (e_prev**_KP)
        h_next = float(np.clip(h_next, _H_MIN, _H_MAX))

        remaining = abs(end - pos)
        step = min(h_next, remaining)
        taus.append(pos + 0.5 * direction * step)
        steps.append(step)

        pos += direction * step
        h = h_next
        e_prev = e_curr

    tau_arr = np.asarray(taus, dtype=np.float64)
    step_arr = np.asarray(steps, dtype=np.float64)
    if not forward:
        order = np.argsort(tau_arr)
        tau_arr = tau_arr[order]
        step_arr = step_arr[order]
    return tau_arr, step_arr


def scan_breadcrumbs(
    trajectory: Trajectory,
) -> tuple[FloatArray, FloatArray, tuple[Breadcrumb, ...]]:
    """Run forward and backward passes and return (bend_score, density, breadcrumbs)."""
    err_fwd = compute_lookahead_error(trajectory, forward=True)
    err_bwd = compute_lookahead_error(trajectory, forward=False)
    bend_score = 0.5 * (err_fwd + err_bwd)

    tau_fwd, step_fwd = drive_gustafsson_pass(trajectory.tau, err_fwd, forward=True)
    tau_bwd, step_bwd = drive_gustafsson_pass(trajectory.tau, err_bwd, forward=False)

    dens_fwd = np.interp(trajectory.tau, tau_fwd, 1.0 / np.maximum(step_fwd, _H_MIN))
    dens_bwd = np.interp(trajectory.tau, tau_bwd, 1.0 / np.maximum(step_bwd, _H_MIN))
    density = 0.5 * (dens_fwd + dens_bwd)

    cum = np.zeros_like(trajectory.tau)
    dtau = np.diff(trajectory.tau)
    cum[1:] = np.cumsum(0.5 * (density[:-1] + density[1:]) * dtau)
    total_mass = float(cum[-1])

    n_crumbs = int(np.clip(round(total_mass), _MIN_CRUMBS, _MAX_CRUMBS))
    target_mass = np.linspace(0.0, total_mass, n_crumbs + 2, dtype=np.float64)[1:-1]
    crumb_taus = np.interp(target_mass, cum, trajectory.tau)

    crumbs = tuple(
        Breadcrumb(
            tau=float(t_c),
            u=float(np.interp(t_c, trajectory.tau, trajectory.u)),
            step=float(1.0 / max(float(np.interp(t_c, trajectory.tau, density)), 1e-6)),
            error=float(np.interp(t_c, trajectory.tau, bend_score)),
        )
        for t_c in crumb_taus
    )
    return bend_score, density, crumbs
