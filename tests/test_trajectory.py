"""Unit tests for the 3-state Kalman RTS smooth trajectory."""

import numpy as np

from retrofit.io import build_trace
from retrofit.trajectory import build_trajectory


def test_zero_noise_limit_interpolates_vertices() -> None:
    t = np.linspace(0.0, 120.0, 12)
    y = 10.0 / (1.0 + np.exp(-0.12 * (t - 60.0)))
    trace = build_trace(t, y)

    traj = build_trajectory(trace)
    u_at_obs = np.interp(trace.tau, traj.tau, traj.u)
    max_err = float(np.max(np.abs(u_at_obs - trace.u_mean)))

    assert max_err < 3e-3
    assert float(np.max(traj.z_lin)) > 3.0


def test_noisy_flat_line_stays_immune() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 100.0, 15)
    y = 10.0 + rng.normal(0.0, 0.3, size=t.size)
    trace = build_trace(t, y)

    traj = build_trajectory(trace)

    assert float(np.max(traj.z_lin)) < 2.0
    assert float(np.max(traj.z_log)) < 2.0
    assert float(np.ptp(traj.u)) < 0.08


def test_non_negativity_on_steep_drop_to_zero() -> None:
    t = np.linspace(0.0, 100.0, 12)
    y = np.maximum(10.0 - 0.35 * t, 0.0)
    trace = build_trace(t, y)

    traj = build_trajectory(trace)

    assert float(np.min(traj.u)) >= 0.0


def test_uncertainty_widens_inside_unmeasured_gap() -> None:
    t = np.array([0.0, 5.0, 10.0, 15.0, 70.0, 75.0, 80.0, 90.0, 100.0])
    y = 10.0 * np.exp(-0.03 * t)
    trace = build_trace(t, y)

    traj = build_trajectory(trace)
    near_obs = traj.tau <= 0.15
    in_gap = (traj.tau >= 0.30) & (traj.tau <= 0.55)

    assert float(np.mean(traj.sigma_u[in_gap])) > 10.0 * float(np.mean(traj.sigma_u[near_obs]))


def test_single_vs_two_compartment_log_curvature() -> None:
    t = np.linspace(0.0, 100.0, 16)
    traj_1c = build_trajectory(build_trace(t, 10.0 * np.exp(-0.04 * t)))
    traj_2c = build_trajectory(build_trace(t, 7.0 * np.exp(-0.18 * t) + 3.0 * np.exp(-0.015 * t)))

    assert float(np.max(traj_1c.z_log)) < 0.5
    assert float(np.max(traj_2c.z_log)) > 8.0
