"""Tests for retrofit.curve shape-first path geometry and the physical Tracer."""

import math
from typing import Any

import numpy as np

from retrofit.curve import (
    PARAMETER_GLOSSARY,
    CurveConfig,
    ExactPath,
    Ride,
    build_curve,
    estimate_noise,
    extract_window_summary,
    ride_path,
    schoenberg_bspline_path,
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

    for denoise in (True, False):
        curve = build_curve(trace, config=CurveConfig(denoise=denoise))
        assert np.all(np.diff(curve.time) > 0.0)
        assert curve.ceiling_violation <= 1e-6
        assert np.all(np.isfinite(curve.ride.swing))
        assert np.all(np.isfinite(curve.ride.ruler))

        summary = curve.summary_dict()
        full_dict = curve.to_dict(include_series=True)
        _assert_no_underscore_keys(summary)
        _assert_no_underscore_keys(full_dict)


_T_OBS = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
_C_OBS = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])


def _ride(t: np.ndarray, y: np.ndarray, tol: float = 1e-6) -> Ride:
    trace = build_trace(t, y, output_name="trace")
    spl = schoenberg_bspline_path(trace.tau, trace.u_mean, return_splines=True)
    return ride_path(ExactPath(*spl), rtol=tol, atol=tol)


def test_tracer_physics_invariants() -> None:
    """Rollercoaster energy & 2-axis Gondola hold, straight lines are quiet, units vanish."""
    for y in (_C_OBS, 1.0 / (1.0 + np.exp(-(_T_OBS - 5.0)))):
        ride = _ride(_T_OBS, y)
        assert np.all(np.diff(ride.param) > 0.0)
        assert float(np.min(ride.coaster_speed)) >= 1.0 - 1e-12
        assert float(np.max(np.abs(ride.coaster_tan))) <= 1.0 + 1e-12
        assert np.all(np.isfinite(ride.coaster_norm))
        assert np.all(np.isfinite(ride.swing_x))
        assert np.all(np.isfinite(ride.swing_y))
        assert np.all(np.isfinite(ride.swing))
        assert np.all(ride.ruler >= 0.0)

    # Units cancel: the same experiment in hours/mg vs seconds/ug gives the same ride.
    a = _ride(_T_OBS, _C_OBS)
    b = _ride(_T_OBS * 3600.0, _C_OBS * 1000.0)
    grid = np.linspace(0.0, float(a.distance[-1]), 400)
    for name in (
        "coaster_speed",
        "coaster_tan",
        "coaster_norm",
        "swing_x",
        "swing_y",
        "swing",
    ):
        fa = np.interp(grid, a.distance, getattr(a, name))
        fb = np.interp(grid, b.distance, getattr(b, name))
        assert float(np.max(np.abs(fa - fb))) < 1e-4

    # Rollercoaster energy physics: v_c >= 1 everywhere, slowest at crest (=1), faster in valleys.
    assert float(np.min(a.coaster_speed)) >= 1.0 - 1e-12
    assert float(np.max(a.coaster_speed)) > 1.2
    assert float(np.max(np.abs(a.coaster_tan))) <= 1.0 + 1e-12
    # 2-axis gondola detects vertical acceleration as well as horizontal.
    assert float(np.max(np.abs(a.swing_x))) > 0.05
    assert float(np.max(np.abs(a.swing_y))) > 0.05

    # A straight flat line: coaster at 1g, zero gondola wobble.
    t = np.linspace(0.0, 10.0, 15)
    flat = _ride(t, np.full_like(t, 2.0))
    assert np.allclose(flat.coaster_speed, 1.0)
    assert float(np.max(np.abs(flat.coaster_tan))) < 1e-9
    assert np.allclose(flat.coaster_norm, 1.0)
    assert float(np.max(np.abs(flat.swing_x))) < 1e-9
    assert float(np.max(np.abs(flat.swing_y))) < 1e-9
    assert float(np.max(np.abs(flat.swing))) < 1e-9

    # A straight sloped line: constant tangent -> zero gondola deflection on both axes.
    sloped = _ride(t, 0.3 + 0.2 * t)
    assert float(np.max(np.abs(sloped.swing_x))) < 1e-9
    assert float(np.max(np.abs(sloped.swing_y))) < 1e-9
    assert float(np.max(sloped.coaster_speed)) > 1.0


def test_tracer_readings_do_not_depend_on_tolerance() -> None:
    """The tolerance sets how many breadcrumbs there are, not what the ride reads."""
    coarse = _ride(_T_OBS, _C_OBS, tol=1e-6)
    fine = _ride(_T_OBS, _C_OBS, tol=1e-8)
    assert fine.param.size > coarse.param.size
    grid = np.linspace(0.0, float(fine.distance[-1]), 400)
    for name in ("coaster_speed", "coaster_tan", "swing_x", "swing_y", "swing"):
        ca = np.interp(grid, coarse.distance, getattr(coarse, name))
        fa = np.interp(grid, fine.distance, getattr(fine, name))
        assert float(np.max(np.abs(ca - fa))) < 1e-2
    segs_c, segs_f = coarse.hot_segments(), fine.hot_segments()
    assert segs_c and len(segs_c) == len(segs_f)
    length = float(fine.distance[-1])
    for (a_c, b_c), (a_f, b_f) in zip(segs_c, segs_f, strict=True):
        assert abs(a_c - a_f) < 10.0 * coarse.rtol * length
        assert abs(b_c - b_f) < 10.0 * coarse.rtol * length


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


def test_talbot_banking_matches_paper_cases() -> None:
    """Talbot et al. 2011: a straight line banks to 45 degrees, an ellipse to a circle."""
    from retrofit.curve.geometry import talbot_aspect

    x = np.linspace(0.0, 1.0, 50)
    assert abs(talbot_aspect(x, 0.2 * x) - 5.0) < 1e-9
    th = np.linspace(0.0, 2.0 * np.pi, 400)
    assert abs(talbot_aspect(np.cos(th), 0.25 * np.sin(th)) - 4.0) < 1e-9
    # Nothing to bank on a flat line.
    assert talbot_aspect(x, np.zeros_like(x)) == 1.0
    # Units cancel.
    a = build_curve(build_trace(_T_OBS, _C_OBS, output_name="h"))
    b = build_curve(build_trace(_T_OBS * 3600.0, _C_OBS * 1000.0, output_name="s"))
    assert abs(a.banking - b.banking) < 1e-12
    # Reported time and height stay in the normalized frame.
    assert abs(float(a.time[0])) < 1e-12 and abs(float(a.time[-1]) - 1.0) < 1e-9


def test_hot_segments_are_ruler_features() -> None:
    """Hot = 0th-derivative TLS ruler features: exact edges, no sigmoid hole, gentle arches."""
    ride = _ride(_T_OBS, _C_OBS)
    segs = ride.hot_segments()
    assert segs
    for a, b in segs:
        assert 0.0 <= a < b <= float(ride.distance[-1])
        # Every interior edge sits on a landed breadcrumb.
        for edge in (a, b):
            if 0.0 < edge < float(ride.distance[-1]):
                i = int(np.argmin(np.abs(ride.distance - edge)))
                assert ride.distance[i] == edge
    for (_, b0), (a1, _) in zip(segs[:-1], segs[1:], strict=True):
        assert b0 < a1

    # Straight lines of any slope produce zero ruler deviation and no hot segments.
    t = np.linspace(0.0, 10.0, 15)
    line_ride = _ride(t, 0.3 + 0.2 * t)
    assert line_ride.hot_segments() == ()
    assert float(np.max(line_ride.ruler)) < 1e-12

    # A sigmoid's flat plateaus trim while its inflection (kappa = 0) stays inside one box.
    t_sig = np.linspace(0.0, 1.0, 64)
    y_sig = 1.0 / (1.0 + np.exp(-16.0 * (t_sig - 0.5)))
    sig_curve = build_curve(build_trace(t_sig, y_sig), config=CurveConfig(denoise=False))
    assert sig_curve.ride is not None
    wins = sig_curve.ride.hot_windows()
    assert len(wins) == 1
    w0, w1 = wins[0]
    assert 0.05 < w0 < 0.40 and 0.60 < w1 < 0.95

    # A gentle arch whose maximum banked |bend| is below 1 is still detected by the ruler.
    y_gentle = 0.1 + 0.8 * t_sig + 0.10 * np.sin(math.pi * t_sig)
    gentle_curve = build_curve(build_trace(t_sig, y_gentle), config=CurveConfig(denoise=False))
    assert float(np.max(np.abs(gentle_curve.ride.bend))) < 1.0
    assert gentle_curve.ride.hot_segments()


def test_adaptive_bspline_parsimony_and_unit_invariance() -> None:
    """Adaptive RDP + Schwarz BIC drops redundant noisy dots, preserves lines, and is unit-free."""
    t = np.linspace(0.0, 10.0, 24)
    line = build_curve(build_trace(t, 0.4 + 0.25 * t, output_name="line"))
    assert line.control_count == 4
    assert line.ride.hot_segments() == ()
    assert float(np.max(np.abs(line.ride.bend))) < 1e-12

    rng = np.random.default_rng(7)
    y_noisy = np.maximum(5.0 * np.exp(-0.35 * t) + rng.normal(0.0, 0.12, size=t.size), 1e-3)
    c_a = build_curve(build_trace(t, y_noisy, output_name="h"))
    c_b = build_curve(build_trace(t * 3600.0, y_noisy * 1000.0, output_name="s"))
    assert c_a.control_count < t.size
    assert c_a.control_count == c_b.control_count
    assert abs(c_a.banking - c_b.banking) < 1e-12
    wa, wb = c_a.ride.hot_windows(), c_b.ride.hot_windows()
    assert len(wa) == len(wb)
    for (a0, a1), (b0, b1) in zip(wa, wb, strict=True):
        assert math.isclose(a0, b0, abs_tol=1e-11)
        assert math.isclose(a1, b1, abs_tol=1e-11)
    assert c_a.ceiling_violation <= 1e-6


