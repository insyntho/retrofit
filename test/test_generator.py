"""Tests for src.gen rune-grammar synthetic curve & feature-box generation."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lib.curve import CurveConfig
from src.gen import (
    CONFERENCE_RUNES,
    LOG_HEIGHT_LOG_X,
    LOG_HEIGHT_X2_NEG,
    LOGIT_X,
    PLAIN_X,
    VALID_SHAPE_TYPES,
    GeneratorConfig,
    InvalidReason,
    Nucleus,
    RuneGenerator,
    RuneSpec,
    SamplingStyle,
    ShapeType,
    XAxis,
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


def test_rune_spec_grammar_and_aliases() -> None:
    assert len(CONFERENCE_RUNES) == 7
    assert len(VALID_SHAPE_TYPES) == 7
    assert not hasattr(ShapeType, "MICHAELIS_MENTEN")
    assert not hasattr(ShapeType, "DAMPED_WAVE")

    assert resolve_rune("plain") == PLAIN_X
    assert resolve_rune("linear") == PLAIN_X
    assert resolve_rune("power") == LOG_HEIGHT_LOG_X
    assert resolve_rune("sqrt") == LOG_HEIGHT_LOG_X
    assert resolve_rune("pulse") == LOG_HEIGHT_X2_NEG
    assert resolve_rune("log-logistic") == LOGIT_X
    assert resolve_rune("logit-log-x") == LOGIT_X
    assert resolve_rune(ShapeType.HILL) == LOGIT_X

    with pytest.raises(ValueError):
        RuneSpec(Nucleus.PLAIN, XAxis.X, components=2)
    with pytest.raises(ValueError):
        RuneSpec(Nucleus.LOG_HEIGHT, XAxis.X, components=1, sign=-1)
    with pytest.raises(ValueError):
        RuneSpec(Nucleus.LOGIT, XAxis.LOG_X)
    with pytest.raises(ValueError):
        resolve_rune("damped-wave")


def test_all_conference_runes_positive_and_all_negative_reasons() -> None:
    fast_cfg = GeneratorConfig(
        curve_config=CurveConfig(n_fine=256, n_arc=64),
    )
    rng = np.random.default_rng(123)

    for rune in CONFERENCE_RUNES:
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
        LOG_HEIGHT_X2_NEG,
        n_positive=12,
        n_negative=12,
        seed=42,
        config=cfg,
    )
    rng_noise = np.random.default_rng(77)
    gen_pulse = RuneGenerator(LOG_HEIGHT_X2_NEG, config=cfg)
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
    assert len(ds_a) == 2 * len(CONFERENCE_RUNES)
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
