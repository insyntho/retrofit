"""Tests for pure compositional Chart + Rune(y, x, m, osc) generator."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import src.gen as gen_mod
from lib.curve import CurveConfig
from src.gen import (
    Chart,
    GeneratorConfig,
    InvalidReason,
    Rune,
    RuneCombo,
    RuneGenerator,
    SamplingStyle,
    XAxis,
    YAxis,
    evaluate_pipeline_on_truth,
    export_samples_jsonl,
    frontier_runes,
    generate_boxer_dataset,
    generate_expert_dataset,
    is_nested_in,
    resolve_rune,
    sample_truth_recipe,
)


def _assert_kebab_keys(obj: Any, prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            assert "_" not in k, f"Expected thing-hyphen / singular key, got {prefix}.{k}"
            _assert_kebab_keys(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_kebab_keys(item, f"{prefix}[{idx}]")


def test_compositional_rune_grammar_combos_and_nesting() -> None:
    assert len(Chart) == 5
    # No preset rune constants, no ShapeType, no TypeGenerator shims.
    assert not hasattr(gen_mod, "ShapeType")
    assert not hasattr(gen_mod, "RUNES")
    assert not hasattr(gen_mod, "PLAIN")
    assert not hasattr(gen_mod, "TypeGenerator")

    r_plain = Rune("plain", "plain", 1, False)
    r_log_y = Rune("log", "plain", 1, False)
    r_two_exp = r_log_y + r_log_y
    assert r_two_exp == Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    assert r_two_exp.chart is Chart.LOG_Y

    # Different runes combine into a RuneCombo and report the chart(s) they fall inside.
    r_osc = Rune("log", "plain", 1, True)
    same_chart_combo = r_log_y + r_osc
    assert isinstance(same_chart_combo, RuneCombo)
    assert same_chart_combo.chart is Chart.LOG_Y

    cross_chart_combo = r_plain + r_osc
    assert isinstance(cross_chart_combo, RuneCombo)
    assert cross_chart_combo.chart is None
    assert cross_chart_combo.charts == frozenset({Chart.PLAIN, Chart.LOG_Y})

    # Round-trip canonical key parsing.
    for r in frontier_runes():
        assert resolve_rune(r.key) == r
        assert isinstance(r.chart, Chart)
        assert r.m >= 1
        assert isinstance(r.osc, bool)

    # Mathematical partial order derived directly from (y, x, m, osc).
    assert is_nested_in(r_plain, r_log_y)
    assert is_nested_in(r_log_y, r_two_exp)
    assert is_nested_in(Rune("logit", "plain", 1, False), Rune("logit", "log", 1, False))
    assert is_nested_in(Rune("plain", "plain", 1, True), Rune("log", "plain", 1, True))
    assert not is_nested_in(r_plain, r_osc)
    assert not is_nested_in(r_log_y, r_osc)

    with pytest.raises(ValueError):
        Rune(YAxis.PLAIN, XAxis.PLAIN, m=0)
    with pytest.raises(ValueError):
        Rune(YAxis.PLAIN, XAxis.PLAIN, m=True)
    with pytest.raises(ValueError):
        resolve_rune("not-a-rune")


def test_all_frontier_runes_positive_and_all_negative_reasons() -> None:
    fast_cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    rng = np.random.default_rng(123)

    for rune in frontier_runes():
        gen = RuneGenerator(rune, config=fast_cfg)
        pos = gen.sample_positive(rng)
        assert pos.rune == rune
        assert pos.target_rune == rune
        assert pos.valid is True
        assert pos.invalid_reason is None
        assert len(pos.truth.ideal_boxes) >= 1
        box0 = pos.truth.ideal_boxes[0]
        assert box0.rune == rune
        assert 0.0 <= box0.time_start < box0.time_end <= 1.0
        assert pos.curve.ceiling_violation <= max(1e-6, 0.25 * pos.curve.noise)

        for reason in InvalidReason:
            neg = gen.sample_negative(rng, reason=reason)
            assert neg.rune is None
            assert neg.valid is False
            assert neg.invalid_reason is reason
            assert neg.curve.ceiling_violation <= max(1e-6, 0.25 * neg.curve.noise)
            if reason is InvalidReason.BAD_BOX:
                assert neg.target_box.iou_1d(neg.truth.ideal_boxes[0]) < 0.45


def test_all_sampling_styles_and_truth_metrics() -> None:
    cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    two_exp = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    samples = generate_expert_dataset(
        two_exp,
        n_positive=12,
        n_negative=12,
        seed=42,
        config=cfg,
    )
    rng_noise = np.random.default_rng(77)
    gen_two = RuneGenerator(two_exp, config=cfg)
    samples.extend(
        gen_two.sample_negative(rng_noise, reason=InvalidReason.PURE_NOISE) for _ in range(4)
    )
    styles = {s.truth.sampling_style for s in samples}
    assert styles == set(SamplingStyle)

    rep = evaluate_pipeline_on_truth(samples)
    assert rep["monotonic-rate"] == 1.0
    assert rep["ceiling-pass-rate"] == 1.0
    _assert_kebab_keys(rep)


def test_plain_line_variant_never_delayed_ramp() -> None:
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 8)
    for _ in range(50):
        rec = sample_truth_recipe(Rune("plain", "plain", 1, False), rng, t, t, variant="line")
        assert rec["variant"] in ("rising", "falling")
        assert rec["raw_boxes"][0][1:] == (0.0, 1.0, 0.5)


def test_boxer_dataset_jsonl_roundtrip_and_determinism(tmp_path: Path) -> None:
    fast_cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    ds_a = generate_boxer_dataset(samples_per_rune=2, seed=99, config=fast_cfg)
    ds_b = generate_boxer_dataset(samples_per_rune=2, seed=99, config=fast_cfg)
    assert len(ds_a) == 2 * len(frontier_runes())
    assert [s.rune for s in ds_a] == [s.rune for s in ds_b]
    assert np.allclose(ds_a[0].curve.height, ds_b[0].curve.height)

    out_file = export_samples_jsonl(ds_a, tmp_path / "boxer.jsonl", include_series=True)
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(ds_a)
    for line in lines:
        rec = json.loads(line)
        _assert_kebab_keys(rec)
        assert rec["valid"] is True
        assert rec["rune"] == rec["target-rune"]
