"""Tests for retrofit.curve shape-first path geometry and the physical Tracer."""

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


def test_theoph_subject1_path_builders_and_serialization() -> None:
    t_obs = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
    c_obs = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])
    trace = build_trace(t_obs, c_obs, output_name="theophylline")

    noise_est = estimate_noise(trace.tau, trace.u_mean, replicate_var=trace.replicate_var)
    assert 0.005 <= noise_est <= 0.04

    for pen in (PenKind.BSPLINE, PenKind.FILLET, PenKind.PCHIP):
        curve = build_curve(trace, config=CurveConfig(pen=pen))
        assert np.all(np.diff(curve.time) > 0.0)
        assert curve.ceiling_violation <= 1e-6
        assert np.all(np.isfinite(curve.swing))

        summary = curve.summary_dict()
        full_dict = curve.to_dict(include_series=True)
        _assert_no_underscore_keys(summary)
        _assert_no_underscore_keys(full_dict)


def test_tracer_physics_invariants() -> None:
    """Loads stay below g, sway is atan(v^2 k / g), the cable car never loops, flat is quiet."""
    t_obs = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
    c_obs = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])
    cfg = CurveConfig()
    g = cfg.gravity
    for trace in (
        build_trace(t_obs, c_obs, output_name="theophylline"),
        build_trace(t_obs, 1.0 / (1.0 + np.exp(-(t_obs - 5.0))), output_name="sigmoid"),
    ):
        curve = build_curve(trace, config=cfg)
        # Speed never exceeds cruise and the corner ceiling holds the side load.
        assert float(np.max(curve.speed)) <= cfg.cruise_speed + 1e-9
        assert float(np.max(np.abs(curve.side_force))) <= cfg.max_side_force + 1e-9
        # Front view: idealized lean.
        assert np.allclose(curve.sway, np.arctan2(curve.side_force, g))
        # Top view: the track keeps pushing on a coaster that only meets gentle loads.
        assert float(np.min(curve.felt_weight)) > -cfg.max_side_force - 1e-9
        # Bottom view: the hanging car never goes over the top.
        assert float(np.max(np.abs(curve.swing))) < math.pi / 2.0

    # A straight flat line: no side load, no sway, felt weight = g, no wobble.
    t = np.linspace(0.0, 10.0, 15)
    flat = build_curve(build_trace(t, np.full_like(t, 2.0), output_name="flat"), config=cfg)
    assert float(np.max(np.abs(flat.side_force))) < 1e-6
    assert float(np.max(np.abs(flat.sway))) < 1e-6
    assert np.allclose(flat.felt_weight, g, atol=1e-6)
    assert float(np.max(np.abs(flat.swing))) < 1e-6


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

    curve = build_curve(trace, config=CurveConfig())
    assert math.isclose(curve.noise, math.sqrt(trace.replicate_var), rel_tol=1e-4)
    assert np.all(curve.corridor_high >= curve.corridor_low)
    assert float(np.max(curve.corridor_high - curve.corridor_low)) > 0.01


def test_lenses_exponential_vs_pulse_and_subwindow_summary() -> None:
    t_exp = np.linspace(0.0, 10.0, 18)
    y_exp = 4.0 * np.exp(-0.25 * t_exp)
    curve_exp = build_curve(build_trace(t_exp, y_exp), config=CurveConfig())
    assert abs(curve_exp.phase_area) < 0.25
    assert float(np.median(np.abs(curve_exp.log_bend[5:-5]))) < 0.15

    t_pk = np.array([0.0, 0.4, 0.8, 1.5, 2.5, 4.0, 6.0, 9.0, 13.0, 18.0, 24.0])
    y_pk = 14.0 * (np.exp(-0.12 * t_pk) - np.exp(-1.2 * t_pk)) + 0.5
    curve_pk = build_curve(build_trace(t_pk, y_pk), config=CurveConfig())
    assert abs(curve_pk.phase_area) > 0.5

    sub = extract_window_summary(curve_pk, 0.0, 0.25)
    full = curve_pk.summary_dict()
    _assert_no_underscore_keys(sub)
    assert sub["frame"]["time-end"] < full["frame"]["time-end"]
    assert sub["length"]["distance"] < full["length"]["distance"]
