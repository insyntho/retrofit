"""Tests for lib.curve shape-first path geometry and the physical Tracer."""

import math
from typing import Any

import numpy as np

from lib.curve import (
    PARAMETER_GLOSSARY,
    CurveConfig,
    Ride,
    build_curve,
    estimate_noise,
    extract_window_summary,
    ride_path,
    schoenberg_bspline_path,
)
from lib.io import build_trace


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
        # Stage I deliberately allows the string to overshoot between pins; it must never
        # ring beyond the observed signal range.
        assert curve.ceiling_violation <= float(np.ptp(trace.u_mean))
        assert np.all(np.isfinite(curve.ride.swing))
        assert np.all(np.isfinite(curve.ride.ruler))

        summary = curve.summary_dict()
        full_dict = curve.to_dict(include_series=True)
        _assert_no_underscore_keys(summary)
        _assert_no_underscore_keys(full_dict)


_T_OBS = np.array([0.00, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37])
_C_OBS = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])


def _ride(t: np.ndarray, y: np.ndarray, n_bins: int = 256) -> Ride:
    trace = build_trace(t, y, output_name="trace")
    spl_x, spl_y = schoenberg_bspline_path(trace.tau, trace.u_mean, return_splines=True)
    return ride_path(spl_x, spl_y, n_bins=n_bins)


def test_tracer_physics_invariants() -> None:
    """Rollercoaster energy & 2-axis Gondola hold, straight lines are quiet, units vanish."""
    for y in (_C_OBS, 1.0 / (1.0 + np.exp(-(_T_OBS - 5.0)))):
        ride = _ride(_T_OBS, y)
        assert np.all(np.diff(ride.distance) > 0.0)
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
    # The gondola swings (angle and rate) on a curve that bends.
    assert float(np.max(np.abs(a.swing_x))) > 1e-3
    assert float(np.max(np.abs(a.swing_y))) > 1e-3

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


def test_tracer_readings_do_not_depend_on_grid_resolution() -> None:
    """Refining n_bins increases sample density without changing the physical ride readings."""
    coarse = _ride(_T_OBS, _C_OBS, n_bins=256)
    fine = _ride(_T_OBS, _C_OBS, n_bins=512)
    assert fine.distance.size > coarse.distance.size
    grid = np.linspace(0.0, float(fine.distance[-1]), 400)
    for name in ("coaster_speed", "coaster_tan", "swing_x", "swing_y", "swing"):
        ca = np.interp(grid, coarse.distance, getattr(coarse, name))
        fa = np.interp(grid, fine.distance, getattr(fine, name))
        assert float(np.max(np.abs(ca - fa))) < 1e-2 * max(1.0, float(np.max(np.abs(fa))))
    segs_c, segs_f = coarse.hot_segments(), fine.hot_segments()
    assert segs_c and len(segs_c) == len(segs_f)
    length = float(fine.distance[-1])
    for (a_c, b_c), (a_f, b_f) in zip(segs_c, segs_f, strict=True):
        assert abs(a_c - a_f) < 0.05 * length
        assert abs(b_c - b_f) < 0.05 * length


def test_parameter_glossary_naming_rule() -> None:
    assert len(PARAMETER_GLOSSARY) >= 14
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
    assert float(np.std(curve_exp.log_rate[5:-5])) < 0.25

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
    from lib.curve.geometry import talbot_aspect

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


def test_hot_segments_are_heat_bursts() -> None:
    """Hot = bursts of the cabin's wobble. Owner, 2026-12-09, verbatim:

    "a monotonically increasing thing is "flat". a parabola is TWO flat sections with something
    interesting where it bends. HOW BIG the "interesting" bounding box is, SHOULD come as a
    result of measurements from the train and gondola braking and accelerating and whatnot"
    """
    ride = _ride(_T_OBS, _C_OBS)
    segs = ride.hot_segments()
    assert segs
    for a, b in segs:
        assert 0.0 <= a < b <= float(ride.distance[-1])
    for (_, b0), (a1, _) in zip(segs[:-1], segs[1:], strict=True):
        assert b0 < a1

    # Straight lines of any slope: zero heat, no bursts.
    t = np.linspace(0.0, 10.0, 15)
    for slope in (0.2, -0.5, 3.0):
        line_ride = _ride(t, 5.0 + slope * t)
        assert line_ride.hot_segments() == ()
        assert float(np.max(line_ride.stroke_width)) < 1e-9

    # A parabola: one burst around the bend, both flanks cold.
    t_p = np.linspace(0.0, 1.0, 15)
    par = build_curve(build_trace(t_p, 0.05 + 4.0 * (t_p - 0.5) ** 2))
    wins = par.ride.hot_windows()
    assert len(wins) == 1
    w0, w1 = wins[0]
    assert 0.0 < w0 < 0.5 < w1 < 1.0
    width = par.ride.stroke_width
    assert float(width[0]) < 0.5 * float(np.max(width))
    assert float(width[-1]) < 0.5 * float(np.max(width))

    # A sharp logistic: the foot and the shoulder bend, the straight middle is quieter, so the
    # midpoint is not inside any burst. (A gentler r = 15 at 15 pins merges into one burst.)
    y_sig = 1.0 / (1.0 + np.exp(-40.0 * (t_p - 0.5)))
    sig = build_curve(build_trace(t_p, y_sig))
    sig_wins = sig.ride.hot_windows()
    assert len(sig_wins) == 2
    assert all(not (a < 0.5 < b) for a, b in sig_wins)


def test_canonical_string_workbench_steps() -> None:
    """Step 1 pins -> step 2 polyline -> step 3 prune + round, with no tuned threshold."""
    from lib.curve import build_string, rdp_keep_indices

    trace = build_trace(_T_OBS, _C_OBS, output_name="theophylline")
    wb = build_string(trace)

    # Steps 1-2: the polyline is exactly the normalized pins.
    assert np.allclose(wb.pins_tau, trace.tau)
    assert np.allclose(wb.pins_u, trace.u_mean)

    # Step 3: the prune tolerance is the measured noise (or below it after bisection).
    assert 0.0 <= wb.prune_tolerance <= max(wb.noise, 1e-12)
    assert wb.kept_count <= trace.tau.size
    assert wb.dropped_count == trace.tau.size - wb.kept_count
    # Every kept node is an actual pin (no invented nodes).
    for tk, uk in zip(wb.kept_tau, wb.kept_u, strict=True):
        i = int(np.argmin(np.abs(trace.tau - tk)))
        assert trace.tau[i] == tk and trace.u_mean[i] == uk

    # Rounding: a genuine cubic, C^2 at every simple interior knot.
    assert wb.spline_y.k == 3
    interior = wb.spline_y.t[4:-4]
    assert np.all(np.diff(interior) > 0.0)

    # No denoising keeps every non-collinear pin.
    wb_full = build_string(trace, denoise=False)
    assert wb_full.prune_tolerance == 0.0
    assert wb_full.kept_count == trace.tau.size

    # RDP is driven by geometry only: collinear pins collapse, a real corner survives.
    x = np.linspace(0.0, 1.0, 10)
    assert rdp_keep_indices(x, 2.0 + 3.0 * x, 0.0).size == 2
    kinked = 2.0 + 3.0 * x
    kinked[4] += 0.5
    assert 4 in set(rdp_keep_indices(x, kinked, 1e-9).tolist())
    assert rdp_keep_indices(x, kinked, 0.6).size == 2


def test_string_workbench_prunes_within_noise_and_is_unit_free() -> None:
    """Pins -> polyline -> prune -> round: a line needs 2 nodes and the result is unit-free."""
    t = np.linspace(0.0, 10.0, 24)
    line = build_curve(build_trace(t, 0.4 + 0.25 * t, output_name="line"))
    assert line.control_count == 2
    assert line.dropped_count == t.size - 2
    assert line.ride.hot_segments() == ()
    assert float(np.max(np.abs(line.ride.bend))) < 1e-12
    assert line.rounding_error <= max(line.noise, math.sqrt(np.finfo(float).eps))
    # Pulling taut is a monotone reparameterization: progress spans exactly [0, 1].
    assert math.isclose(float(line.taut_progress[0]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(line.taut_progress[-1]), 1.0, abs_tol=1e-12)
    assert np.all(np.diff(line.taut_progress) > 0.0)
    assert line.stroke_width.shape == line.progress.shape

    rng = np.random.default_rng(7)
    y_noisy = np.maximum(5.0 * np.exp(-0.35 * t) + rng.normal(0.0, 0.12, size=t.size), 1e-3)
    c_a = build_curve(build_trace(t, y_noisy, output_name="h"))
    c_b = build_curve(build_trace(t * 3600.0, y_noisy * 1000.0, output_name="s"))
    assert c_a.control_count < t.size
    assert c_a.control_count == c_b.control_count
    assert c_a.dropped_count == c_b.dropped_count
    assert abs(c_a.banking - c_b.banking) < 1e-12
    wa, wb = c_a.ride.hot_windows(), c_b.ride.hot_windows()
    assert len(wa) == len(wb)
    for (a0, a1), (b0, b1) in zip(wa, wb, strict=True):
        assert math.isclose(a0, b0, abs_tol=1e-11)
        assert math.isclose(a1, b1, abs_tol=1e-11)
    assert c_a.ceiling_violation <= 1e-6




def test_gondola_rings_then_amortizes() -> None:
    """Owner, 2026-12-09: "don't let it wobble forever. ammortize it".

    Straight -> enter a steady turn -> straight. The cabin is still on the straights and in
    the steady part of the turn; it swings past zero after each change (it rings) and its
    energy dies out by the end (it amortizes).
    """
    from lib.curve.ride import _gondola

    s = np.linspace(0.0, 6.0, 6001)
    bend = np.where((s >= 1.0) & (s < 2.0), 0.8, 0.0)  # a 1-unit steady turn
    psi, _, energy, envelope = _gondola(s, bend, omega=4.0 * math.pi)

    assert float(np.max(energy[s < 1.0])) < 1e-20  # straight: still
    after = (s > 2.0) & (np.abs(psi) > 1e-6)
    assert np.any(np.diff(np.sign(psi[after])) != 0)  # rings
    e_peak = float(np.max(energy))
    assert e_peak > 0.0
    assert float(energy[-1]) < 1e-3 * e_peak  # amortized
    # Deep inside the steady turn the cabin has calmed down again: steady = cold.
    mid_turn = (s > 1.8) & (s < 2.0)
    assert float(np.max(energy[mid_turn])) < 0.1 * e_peak
    # The envelope never drops faster than the cabin's own ring-down, and never below energy.
    assert np.all(envelope >= energy - 1e-15)


def test_gondola_swings_harder_when_the_coaster_is_faster() -> None:
    """The cabin rides at the coaster's energy speed: same bend, faster car, bigger swing."""
    from lib.curve.ride import _gondola

    s = np.linspace(0.0, 4.0, 4001)
    bend = np.where((s >= 1.0) & (s < 1.3), 2.0, 0.0)
    _, _, e_slow, _ = _gondola(s, bend, np.ones_like(s), omega=4.0 * math.pi)
    _, _, e_fast, _ = _gondola(s, bend, np.full_like(s, 1.7), omega=4.0 * math.pi)
    assert float(np.max(e_fast)) > 1.5 * float(np.max(e_slow))


def test_jerk_channels_match_finite_differences_and_vanish_on_lines() -> None:
    """jerk_tan / jerk_norm are d/dt of the felt acceleration components, in ride time."""
    t = np.linspace(0.0, 1.0, 40)
    ride = _ride(t, 0.2 + np.exp(-((t - 0.5) ** 2) / 0.02))
    assert ride.clock is not None and np.all(np.diff(ride.clock) >= 0.0)
    fd_tan = np.gradient(ride.coaster_tan, ride.clock)
    fd_norm = np.gradient(ride.coaster_norm, ride.clock)
    inner = slice(5, -5)
    scale_t = float(np.max(np.abs(ride.jerk_tan)))
    scale_n = float(np.max(np.abs(ride.jerk_norm)))
    assert np.median(np.abs(fd_tan[inner] - ride.jerk_tan[inner])) < 0.02 * scale_t
    assert np.median(np.abs(fd_norm[inner] - ride.jerk_norm[inner])) < 0.02 * scale_n

    line = _ride(t, 0.3 + 0.2 * t)
    assert float(np.max(np.abs(line.jerk_tan))) < 1e-9
    assert float(np.max(np.abs(line.jerk_norm))) < 1e-9
    assert float(np.max(line.cabin_energy)) < 1e-18
    assert float(np.max(line.heat)) < 1e-18
    assert line.hot_segments() == ()
