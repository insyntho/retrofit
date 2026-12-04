"""Unit tests for the Gustafsson car scanner and Alpha/Theta/Beta box hierarchy."""

import numpy as np
import pytest

from retrofit.io import build_trace
from retrofit.scanner import scan_trace
from retrofit.types import Alpha, Beta, Box, ScanResult, Theta


def _assert_non_overlapping_hierarchy(res: ScanResult) -> None:
    assert len(res.alphas) >= 1
    assert res.alphas[0].tau_start == pytest.approx(0.0)
    assert res.alphas[-1].tau_end == pytest.approx(1.0)
    for k in range(len(res.alphas) - 1):
        assert res.alphas[k].tau_end == pytest.approx(res.alphas[k + 1].tau_start)
        assert res.alphas[k].tau_end <= res.alphas[k + 1].tau_start

    for k in range(len(res.thetas) - 1):
        assert res.thetas[k].tau_end < res.thetas[k + 1].tau_start

    for k in range(len(res.betas) - 1):
        assert res.betas[k].tau_end <= res.betas[k + 1].tau_start

    for beta in res.betas:
        assert isinstance(beta, Beta) and isinstance(beta, Box)
        alpha = res.alphas[beta.alpha_index]
        theta = res.thetas[beta.theta_index]
        assert isinstance(alpha, Alpha) and isinstance(theta, Theta)
        assert alpha.tau_start <= beta.tau_start <= beta.tau_end <= alpha.tau_end
        assert theta.tau_start <= beta.tau_start <= beta.tau_end <= theta.tau_end
        assert beta.index in theta.beta_indices


def test_forward_backward_symmetry_on_centered_pulse() -> None:
    t = np.linspace(0.0, 120.0, 16)
    y = 10.0 * np.exp(-0.5 * ((t - 60.0) / 14.0) ** 2)

    res = scan_trace(build_trace(t, y))
    _assert_non_overlapping_hierarchy(res)

    assert len(res.alphas) == 1
    assert len(res.thetas) == 1
    assert len(res.betas) == 3
    peak_box = res.betas[1]
    assert peak_box.curvature_sign == -1
    assert 0.5 * (peak_box.tau_start + peak_box.tau_end) == pytest.approx(0.5, abs=0.02)
    assert res.betas[0].tau_start + res.betas[2].tau_end == pytest.approx(1.0, abs=0.02)


def test_scenario1_two_step_staircase_cuts_middle_shelf() -> None:
    t = np.linspace(0.0, 120.0, 22)
    y = 0.05 + 0.35 / (1.0 + np.exp(-0.4 * (t - 27.5))) + 0.60 / (1.0 + np.exp(-0.4 * (t - 85.0)))

    res = scan_trace(build_trace(t, y))
    _assert_non_overlapping_hierarchy(res)

    assert len(res.alpha_cuts) == 1
    cut = res.alpha_cuts[0]
    assert 0.35 <= cut <= 0.58
    assert len(res.alphas) == 2
    assert len(res.thetas) == 2
    assert len(res.betas) == 4
    assert [b.curvature_sign for b in res.betas] == [1, -1, 1, -1]
    for box in res.betas:
        assert not (box.tau_start < cut < box.tau_end)


def test_bateman_pulse_theta_context_and_tight_peak_beta() -> None:
    rng = np.random.default_rng(7)
    t = np.array([0, 4, 8, 12, 18, 25, 35, 48, 65, 85, 105, 120], dtype=float)
    y = np.maximum(
        16.0 * (np.exp(-0.025 * t) - np.exp(-0.11 * t)) + rng.normal(0.0, 0.25, t.size), 0.0
    )

    res = scan_trace(build_trace(t, y))
    _assert_non_overlapping_hierarchy(res)

    assert len(res.thetas) == 1
    assert res.thetas[0].tau_start == pytest.approx(0.0)
    assert len(res.betas) == 1
    assert res.betas[0].curvature_sign == -1
    assert res.betas[0].u_min > 0.75 * res.betas[0].u_max


def test_two_compartment_knee_and_gentle_single_exp_fallback() -> None:
    t = np.linspace(0.0, 100.0, 16)
    res_1c = scan_trace(build_trace(t, 10.0 * np.exp(-0.015 * t)))
    res_2c = scan_trace(build_trace(t, 7.0 * np.exp(-0.18 * t) + 3.0 * np.exp(-0.015 * t)))

    _assert_non_overlapping_hierarchy(res_1c)
    _assert_non_overlapping_hierarchy(res_2c)

    assert len(res_1c.betas) == 1
    assert res_1c.betas[0].max_z_log < 1.0

    assert len(res_2c.thetas) == 1
    assert res_2c.thetas[0].tau_start == pytest.approx(0.0)
    assert len(res_2c.betas) == 1
    assert res_2c.betas[0].tau_start > 0.01
    assert res_2c.betas[0].tau_end < 0.35
    assert res_2c.betas[0].max_z_log > 8.0


def test_noisy_flat_has_zero_betas_and_thetas() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 100.0, 15)
    y = 10.0 + rng.normal(0.0, 0.3, size=t.size)

    res = scan_trace(build_trace(t, y))
    _assert_non_overlapping_hierarchy(res)

    assert len(res.breadcrumbs) <= 20
    assert len(res.alphas) == 1
    assert len(res.thetas) == 0
    assert len(res.betas) == 0


def test_periodic_damped_wave_theta_wraps_individual_betas() -> None:
    t = np.linspace(0.0, 100.0, 40)
    y = 5.0 + 3.0 * np.exp(-0.02 * t) * np.sin(0.22 * t)

    res = scan_trace(build_trace(t, y))
    _assert_non_overlapping_hierarchy(res)

    assert len(res.thetas) == 1
    assert res.thetas[0].is_periodic
    assert res.thetas[0].cycle_count >= 3
    assert len(res.betas) >= 4
