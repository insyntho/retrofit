"""Tests for supervised regime routing, parallel dataset gen, checkpointing, and eval overlays."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from retrofit.eval import build_curated_cases, evaluate_cases, sample_random_cases
from retrofit.ml import (
    N_CURVE_CHANNELS,
    N_SAMPLES,
    generate_symmetric_dataset,
    load_moe,
    save_moe,
    train_moe_from_dataset,
)
from retrofit.objects import DampedWave, Exponential, Linear, Logistic, Pulse
from retrofit.viz import plot_eval_outcomes


def test_parallel_dataset_supervised_regime_and_checkpoint(tmp_path: Path) -> None:
    objs = [Linear(), Exponential(), Logistic(), Pulse(), DampedWave()]
    ds = generate_symmetric_dataset(objs, samples_per_object=35, seed=9, n_jobs=2)

    assert ds.curves.shape == (len(objs) * 35, N_CURVE_CHANNELS, N_SAMPLES)
    assert ds.regimes.shape == (len(objs) * 35,)
    assert np.all((ds.regimes >= 0) & (ds.regimes <= 3))

    model, metrics = train_moe_from_dataset(ds, epochs=35, batch_size=32, seed=9)
    assert metrics["regime_acc"] >= 0.70

    ckpt = tmp_path / "moe.pt"
    save_moe(model, ckpt, metrics)
    restored, loaded_metrics = load_moe(ckpt)

    assert restored.object_names == model.object_names
    assert loaded_metrics["top1_acc"] == metrics["top1_acc"]
    r_orig, _ = model.predict_ranked(ds.curves[0], ds.contexts[0])
    r_rest, _ = restored.predict_ranked(ds.curves[0], ds.contexts[0])
    assert r_orig[0][0] == r_rest[0][0]


def test_eval_suite_curated_random_and_overlay_plot() -> None:
    curated = build_curated_cases(seed=7)
    assert len(curated) == 5

    random_cases = sample_random_cases([Linear(), Logistic(), Pulse()], n_cases=2, seed=12)
    assert len(random_cases) == 2

    outcomes = evaluate_cases([curated[0], curated[4], random_cases[0]], top_k=5)
    assert outcomes[0].matched_truth
    assert outcomes[0].reality_nrmse is not None and outcomes[0].reality_nrmse < 0.05
    assert outcomes[1].matched_truth  # V-Cliff OOD rejected cleanly

    fig = plot_eval_outcomes(outcomes)
    assert len(fig.axes) >= 6
    plt.close(fig)
