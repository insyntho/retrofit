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
from lib.curve.taut import DOT_DERIVED_NAMES, TautString
from lib.objects import Exponential, Linear, Logistic, Pulse
from lib.runes import Chart
from lib.types import Stage1Result, Stage2Result
from src.model.features import extract_curve_features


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



def test_stage1_cannot_reach_the_dots() -> None:
    """Build the string, throw the dots away, and run every Stage-I reader on what's left.

    Owner, 2026-12-09: "once you have the string, ignore the dots and whatever. you only have
    the wavy bendy path". The TautString has no field that remembers the dots, and the readers
    give identical answers whether they start from the Curve or from the bare string.
    """
    trace = _logistic_trace()
    curve = build_curve(trace)
    string = curve.taut
    assert isinstance(string, TautString)
    field_names = {f.name for f in fields(TautString)}
    assert not (field_names & DOT_DERIVED_NAMES), field_names & DOT_DERIVED_NAMES

    # Poison every dot-derived field on the Curve. If any Stage-I reader still looked at the
    # dots, the noise, the residuals or the pin layout, its answer would move.
    rng = np.random.default_rng(0)
    poisoned = replace(
        curve,
        trace=replace(
            trace,
            u_mean=rng.uniform(0, 5, trace.u_mean.size),
            y_raw=rng.uniform(0, 5, trace.y_raw.shape),
        ),
        noise=0.37,
        rmse=0.91,
        residual=rng.normal(size=curve.residual.size),
        sample_time=np.sort(rng.uniform(0, 1, curve.sample_time.size)),
        gap=rng.uniform(size=curve.gap.size),
        corridor_low=-np.ones_like(curve.corridor_low),
        corridor_high=np.ones_like(curve.corridor_high),
    )

    from_string = read_string_shape(string)
    from_poison = read_string_shape(poisoned)
    assert from_string.primary_rune == from_poison.primary_rune
    assert from_string.contenders == from_poison.contenders
    assert [m.score for m in from_string.matches] == [m.score for m in from_poison.matches]

    ch_a, ctx_a = extract_curve_features(string)
    ch_b, ctx_b = extract_curve_features(poisoned)
    np.testing.assert_array_equal(ch_a, ch_b)
    np.testing.assert_array_equal(ctx_a, ctx_b)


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
