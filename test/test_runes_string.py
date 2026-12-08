"""Tests for string-first Chart/Rune shape discovery and string-guided ODE fitting."""

import numpy as np

from lib import (
    Chart,
    Rune,
    build_curve,
    build_trace,
    discover,
    read_string_shape,
)
from lib.objects import Exponential, Linear, Logistic, Pulse
from lib.runes import XAxis, YAxis, chart_linearity_on_string


def test_chart_linearity_identifies_straightening_planes_on_string() -> None:
    x = np.linspace(0.0, 1.0, 64)

    lin_r2 = chart_linearity_on_string(x, 0.2 + 0.8 * x)
    assert lin_r2[Chart.PLAIN] > 0.999

    exp_r2 = chart_linearity_on_string(x, np.exp(-4.0 * x))
    assert exp_r2[Chart.LOG_Y] > 0.999
    assert exp_r2[Chart.LOG_Y] > exp_r2[Chart.PLAIN]

    sig_r2 = chart_linearity_on_string(x, 1.0 / (1.0 + np.exp(-12.0 * (x - 0.5))))
    assert sig_r2[Chart.LOGIT] > 0.99
    assert sig_r2[Chart.LOGIT] > sig_r2[Chart.PLAIN]


def test_read_string_shape_works_at_6_pins_and_maps_to_ode() -> None:
    # 6 sparse pins on a Pulse turnaround curve — string shape reader must still identify Pulse.
    t6 = np.array([0.0, 4.0, 12.0, 28.0, 60.0, 120.0], dtype=float)
    y6 = 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t6) - np.exp(-0.11 * t6))
    curve_p = build_curve(build_trace(t6, y6, output_name="CO2"))
    shape_p = read_string_shape(curve_p)

    assert shape_p.primary_rune == Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    assert shape_p.primary_object == "Pulse"
    assert shape_p.ranked_objects[0] == "Pulse"
    # The best Rune must explain the string within the curve's own measurement noise band.
    assert shape_p.matches[0].string_nrmse <= curve_p.noise

    # 8 pins on a Logistic S-curve -> logit chart & Logistic mechanism.
    t8 = np.linspace(0.0, 100.0, 8)
    y8 = 10.0 / (1.0 + 19.0 * np.exp(-0.08 * t8))
    curve_s = build_curve(build_trace(t8, y8, output_name="OD600"))
    shape_s = read_string_shape(curve_s)

    assert shape_s.primary_chart is Chart.LOGIT
    assert shape_s.primary_object in ("Logistic", "Hill")
    assert "Logistic" in shape_s.ranked_objects[:2]

    # 8 pins on a straight line -> plain chart & Linear mechanism.
    y_lin = 1.0 + 0.05 * t8
    curve_l = build_curve(build_trace(t8, y_lin, output_name="Y"))
    shape_l = read_string_shape(curve_l)
    assert shape_l.primary_rune == Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False)
    assert shape_l.primary_object == "Linear"


def test_discover_uses_string_shape_for_shortlisting_and_box_predictions() -> None:
    t = np.linspace(0.0, 100.0, 14)
    y = 10.0 / (1.0 + 19.0 * np.exp(-0.08 * t))
    trace = build_trace(t, y, output_name="OD600")

    res = discover(trace, objects=[Linear(), Exponential(), Logistic(), Pulse()], top_k=2)
    assert res.string_shape is not None
    assert res.string_shape.primary_chart is Chart.LOGIT
    assert len(res.box_predictions) >= 1
    assert all(bp.status == "rune" for bp in res.box_predictions)
    assert res.status == "ok"
    assert res.candidates[0].object_name == "Logistic"
    assert res.candidates[0].string_nrmse < 0.03


def test_strict_stage1_and_stage2_independence_and_time_scale_invariance() -> None:
    from lib import stage1_read_shape, stage2_fit_parameters

    t_sec = np.array([0.0, 4.0, 12.0, 28.0, 60.0, 120.0], dtype=float)
    y = 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t_sec) - np.exp(-0.11 * t_sec))

    # Stage I alone: Dots -> Spline -> Ride -> Pull Taut -> Shape (no ODE catalog needed).
    s1_sec = stage1_read_shape(build_trace(t_sec, y, output_name="CO2"))
    s1_ms = stage1_read_shape(build_trace(t_sec * 1000.0, y, output_name="CO2"))

    assert s1_sec.curve.ride.progress[0] == 0.0
    assert abs(float(s1_sec.curve.ride.progress[-1]) - 1.0) < 1e-12
    assert s1_sec.curve.ride.stroke_width.shape == s1_sec.curve.ride.ruler.shape
    assert s1_sec.string_shape.primary_object == "Pulse"
    # Dimensionless invariance: seconds vs milliseconds yield identical Stage-I verdict & scores.
    assert s1_sec.ranked_objects == s1_ms.ranked_objects
    assert np.isclose(
        s1_sec.string_shape.matches[0].score,
        s1_ms.string_shape.matches[0].score,
        rtol=1e-6,
    )

    # Stage II alone: Retrofit-independent parameter optimizer (curve=None).
    s2 = stage2_fit_parameters(
        build_trace(t_sec, y, output_name="CO2"),
        objects=[Linear(), Pulse()],
        curve=None,
    )
    assert s2.status in ("ok", "underdetermined")
    assert s2.candidates[0].object_name == "Pulse"
    assert s2.candidates[0].nrmse < 0.05
