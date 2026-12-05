"""Tests for retrofit.curve shape-first path geometry, pens, and ghost verification."""

import math
from typing import Any

import numpy as np

from retrofit.curve import (
    PARAMETER_GLOSSARY,
    CurveConfig,
    PenKind,
    build_curve,
    estimate_noise,
    extract_window_summary,
)
from retrofit.io import build_trace


def _assert_no_underscore_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            assert "_" not in k, f"Serialized key {path}.{k} must use thing-hyphen"
            _assert_no_underscore_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_underscore_keys(item, f"{path}[{idx}]")


def test_theoph_subject1_both_pens_and_two_axis_ghosts() -> None:
    t_obs = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
    c_obs = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])
    trace = build_trace(t_obs, c_obs, output_name="theophylline")

    noise_est = estimate_noise(trace.tau, trace.u_mean, replicate_var=trace.replicate_var)
    assert 0.005 <= noise_est <= 0.04

    for pen in (PenKind.BSPLINE, PenKind.FILLET, PenKind.PCHIP):
        cfg = CurveConfig(pen=pen, include_ghosts=True, n_data_ghosts=16, ghost_seed=7)
        curve = build_curve(trace, config=cfg)
        assert np.all(np.diff(curve.time) > 0.0)
        assert curve.ceiling_violation <= 1e-6

        stab = curve.stability
        assert stab is not None
        assert stab.all_monotonic
        assert stab.max_ceiling_violation <= 1e-6
        assert stab.n_pen_ghosts >= 21

        peak_idx = int(np.argmax(np.abs(stab.bend_gated)))
        assert float(stab.bend_gated[peak_idx]) < -30.0
        assert float(stab.bend_agreement[peak_idx]) >= 0.90
        assert float(np.max(stab.bend_snr)) > 3.0

        summary = curve.summary_dict()
        full_dict = curve.to_dict(include_series=True)
        _assert_no_underscore_keys(summary)
        _assert_no_underscore_keys(full_dict)
        _assert_no_underscore_keys(stab.to_dict())


def test_parameter_glossary_naming_rule() -> None:
    assert len(PARAMETER_GLOSSARY) >= 17
    for k in PARAMETER_GLOSSARY:
        assert "_" not in k
        assert k == k.lower()


def test_replicates_corridor_and_exact_noise() -> None:
    rng = np.random.default_rng(11)
    t = np.linspace(0.0, 20.0, 12)
    y_clean = 5.0 * np.exp(-0.15 * t)
    y_reps = np.maximum(y_clean[:, None] + rng.normal(0.0, 0.15, size=(t.size, 3)), 0.0)
    trace = build_trace(t, y_reps)
    assert trace.replicate_var is not None

    curve = build_curve(trace, config=CurveConfig(include_ghosts=False))
    assert math.isclose(curve.noise, math.sqrt(trace.replicate_var), rel_tol=1e-4)
    assert np.all(curve.corridor_high >= curve.corridor_low)
    assert float(np.max(curve.corridor_high - curve.corridor_low)) > 0.01


def test_lenses_exponential_vs_pulse_and_subwindow_summary() -> None:
    t_exp = np.linspace(0.0, 10.0, 18)
    y_exp = 4.0 * np.exp(-0.25 * t_exp)
    curve_exp = build_curve(build_trace(t_exp, y_exp), config=CurveConfig(include_ghosts=False))
    assert abs(curve_exp.phase_area) < 0.25
    assert float(np.median(np.abs(curve_exp.log_bend[5:-5]))) < 0.15

    t_pk = np.array([0.0, 0.4, 0.8, 1.5, 2.5, 4.0, 6.0, 9.0, 13.0, 18.0, 24.0])
    y_pk = 14.0 * (np.exp(-0.12 * t_pk) - np.exp(-1.2 * t_pk)) + 0.5
    curve_pk = build_curve(build_trace(t_pk, y_pk), config=CurveConfig(include_ghosts=False))
    assert abs(curve_pk.phase_area) > 0.5

    sub = extract_window_summary(curve_pk, 0.0, 0.25)
    full = curve_pk.summary_dict()
    _assert_no_underscore_keys(sub)
    assert sub["frame"]["time-end"] < full["frame"]["time-end"]
    assert sub["length"]["distance"] < full["length"]["distance"]
