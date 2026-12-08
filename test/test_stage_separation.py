"""Strict Stage I (shape on the string) vs Stage II (ODE parameters) separation."""

from dataclasses import fields, replace

import numpy as np

from lib import (
    build_curve,
    build_trace,
    discover,
    read_string_shape,
    stage1_read_shape,
    stage2_fit_parameters,
)
from lib.objects import Exponential, Linear, Logistic, Pulse
from lib.runes import Chart
from lib.types import Stage1Result, Stage2Result


def _logistic_trace():
    t = np.linspace(0.0, 100.0, 15)
    y = 10.0 / (1.0 + 19.0 * np.exp(-0.08 * t))
    return build_trace(t, y, output_name="OD600")


def test_stage1_carries_no_parameter_fit_and_reads_only_the_string() -> None:
    trace = _logistic_trace()
    s1 = stage1_read_shape(trace)
    assert isinstance(s1, Stage1Result)
    names = {f.name for f in fields(Stage1Result)}
    assert "theta" not in names and "candidates" not in names

    # Shape matches carry shape parameters, never an ODE CandidateFit.
    for match in s1.string_shape.matches:
        assert not hasattr(match, "theta")
        assert not hasattr(match, "aicc")

    # Replace every raw dot height with zeros but keep the string: the shape must not move.
    curve = build_curve(trace)
    fake_trace = replace(
        trace,
        u_mean=np.zeros_like(trace.u_mean),
        y_raw=np.zeros_like(trace.y_raw),
    )
    shape_real = read_string_shape(curve)
    shape_fake = read_string_shape(replace(curve, trace=fake_trace))
    assert shape_real.primary_rune == shape_fake.primary_rune
    assert shape_real.contenders == shape_fake.contenders
    assert [m.object_name for m in shape_real.matches] == [
        m.object_name for m in shape_fake.matches
    ]


def test_stage2_runs_without_stage1() -> None:
    s2 = stage2_fit_parameters(
        _logistic_trace(), objects=[Exponential(), Logistic()], curve=None
    )
    assert isinstance(s2, Stage2Result)
    assert s2.candidates
    assert s2.candidates[0].object_name in ("Exponential", "Logistic")
    assert all(c.antimony for c in s2.candidates)


def test_stage1_is_independent_of_the_stage2_object_catalog() -> None:
    trace = _logistic_trace()
    a = discover(trace, objects=[Linear(), Exponential()], top_k=2)
    b = discover(trace, objects=[Logistic(), Pulse()], top_k=2)

    assert a.string_shape.primary_rune == b.string_shape.primary_rune
    assert a.string_shape.contenders == b.string_shape.contenders
    assert a.curve.banking == b.curve.banking
    # Stage II is allowed to differ: it only sees the shortlist handed to it.
    assert {c.object_name for c in a.candidates} != {c.object_name for c in b.candidates}


def test_shape_is_invariant_to_parameter_values() -> None:
    t = np.linspace(0.0, 100.0, 15)
    logistic_objects = set()
    for steepness in (0.05, 0.08, 0.12):
        y = 10.0 / (1.0 + 19.0 * np.exp(-steepness * t))
        shape = read_string_shape(build_curve(build_trace(t, y)))
        assert shape.primary_chart is Chart.LOGIT
        logistic_objects.add(shape.primary_object)
    assert logistic_objects <= {"Logistic", "Hill"}

    # Hill with different exponents is still the same Rune (same shape, different params).
    hill_runes = set()
    for exponent in (2.0, 3.0, 5.0):
        y = 10.0 * t**exponent / (30.0**exponent + t**exponent)
        shape = read_string_shape(build_curve(build_trace(t, y)))
        hill_runes.add(shape.primary_rune)
    assert len(hill_runes) == 1


def test_stage1_is_unit_free() -> None:
    t = np.linspace(0.0, 50.0, 14)
    y = 5.0 * np.exp(-0.05 * t)
    a = stage1_read_shape(build_trace(t, y))
    b = stage1_read_shape(build_trace(t * 3600.0, y * 1000.0))
    assert a.string_shape.primary_rune == b.string_shape.primary_rune
    assert abs(a.curve.banking - b.curve.banking) < 1e-12
    assert a.curve.control_count == b.curve.control_count
