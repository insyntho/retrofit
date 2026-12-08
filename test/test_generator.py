"""Tests for src.gen Chart + Rune synthetic curve & feature-box generation."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lib.curve import CurveConfig
from src.gen import (
    LOG_LOG,
    LOG_Y_DIFF,
    LOG_Y_OSC,
    LOGIT,
    PLAIN,
    RUNES,
    VALID_SHAPE_TYPES,
    Chart,
    GeneratorConfig,
    InvalidReason,
    Rune,
    RuneGenerator,
    SamplingStyle,
    ShapeType,
    evaluate_pipeline_on_truth,
    export_samples_jsonl,
    generate_boxer_dataset,
    generate_expert_dataset,
    resolve_rune,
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


def test_chart_and_rune_grammar_and_aliases() -> None:
    assert len(Chart) == 5
    assert len(RUNES) == 8
    assert len(VALID_SHAPE_TYPES) == 8
    assert not hasattr(ShapeType, "MICHAELIS_MENTEN")
    assert not hasattr(ShapeType, "DAMPED_WAVE")

    assert resolve_rune("plain") == PLAIN
    assert resolve_rune("linear") == PLAIN
    assert resolve_rune("power") == LOG_LOG
    assert resolve_rune("sqrt") == LOG_LOG
    assert resolve_rune("pulse") == LOG_Y_DIFF
    assert resolve_rune("wave") == LOG_Y_OSC
    assert resolve_rune("osc") == LOG_Y_OSC
    assert resolve_rune("log-logistic") == LOGIT
    assert resolve_rune(ShapeType.HILL) == LOGIT

    # Every field of Rune(chart, m, s, osc) has a real concrete value.
    for r in RUNES:
        assert isinstance(r.chart, Chart)
        assert r.m in (1, 2)
        assert r.s in (-1, 1)
        assert isinstance(r.osc, bool)

    with pytest.raises(ValueError):
        Rune(Chart.PLAIN, m=3)
    with pytest.raises(ValueError):
        Rune(Chart.LOG_Y, m=1, s=0)
    with pytest.raises(ValueError):
        resolve_rune("michaelis-menten")


def test_all_runes_positive_and_all_negative_reasons() -> None:
    fast_cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    rng = np.random.default_rng(123)

    for rune in RUNES:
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
        # The pen smooths through denoised controls, so a flank ray may be exceeded by a small
        # fraction of sigma (worst observed 0.08); a quarter of the noise is the guarantee.
        assert pos.curve.ceiling_violation <= max(1e-6, 0.25 * pos.curve.noise)

        for reason in InvalidReason:
            neg = gen.sample_negative(rng, reason=reason)
            assert neg.rune is None
            assert neg.label is ShapeType.INVALID
            assert neg.valid is False
            assert neg.invalid_reason is reason
            assert neg.curve.ceiling_violation <= max(1e-6, 0.25 * neg.curve.noise)
            if reason is InvalidReason.BAD_BOX:
                assert neg.target_box.iou_1d(neg.truth.ideal_boxes[0]) < 0.45


def test_all_sampling_styles_and_truth_metrics() -> None:
    cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    samples = generate_expert_dataset(
        LOG_Y_DIFF,
        n_positive=12,
        n_negative=12,
        seed=42,
        config=cfg,
    )
    rng_noise = np.random.default_rng(77)
    gen_pulse = RuneGenerator(LOG_Y_DIFF, config=cfg)
    samples.extend(
        gen_pulse.sample_negative(rng_noise, reason=InvalidReason.PURE_NOISE) for _ in range(4)
    )
    styles = {s.truth.sampling_style for s in samples}
    assert styles == set(SamplingStyle)

    rep = evaluate_pipeline_on_truth(samples)
    assert rep["monotonic-rate"] == 1.0
    assert rep["ceiling-pass-rate"] == 1.0
    _assert_kebab_keys(rep)


def test_boxer_dataset_jsonl_roundtrip_and_determinism(tmp_path: Path) -> None:
    fast_cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    ds_a = generate_boxer_dataset(samples_per_type=2, seed=99, config=fast_cfg)
    ds_b = generate_boxer_dataset(samples_per_type=2, seed=99, config=fast_cfg)
    assert len(ds_a) == 2 * len(RUNES)
    assert [s.rune for s in ds_a] == [s.rune for s in ds_b]
    assert np.allclose(ds_a[0].curve.height, ds_b[0].curve.height)

    out_file = export_samples_jsonl(ds_a, tmp_path / "boxer.jsonl", include_series=True)
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(ds_a)
    for line in lines:
        rec = json.loads(line)
        _assert_kebab_keys(rec)
        assert rec["valid"] is True
        assert rec["label"] == rec["target-type"]
        assert rec["rune"] == rec["target-rune"]
