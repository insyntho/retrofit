"""Tests for supervised regime routing, parallel dataset gen, checkpointing, and eval overlays."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval import build_curated_cases, evaluate_cases, sample_random_cases
from lib.objects import BiExponential, Exponential, Linear, Logistic, Pulse
from lib.viz import plot_eval_outcomes
from src.model import (
    N_CURVE_CHANNELS,
    N_SAMPLES,
    generate_symmetric_dataset,
    load_moe,
    save_moe,
    train_moe_from_dataset,
)


def test_parallel_dataset_and_checkpoint(tmp_path: Path) -> None:
    objs = [Linear(), Exponential(), Logistic(), Pulse(), BiExponential()]
    ds = generate_symmetric_dataset(objs, samples_per_object=35, seed=9, n_jobs=2)

    assert ds.curves.shape == (len(objs) * 35, N_CURVE_CHANNELS, N_SAMPLES)

    model, metrics = train_moe_from_dataset(ds, epochs=35, batch_size=32, seed=9)
    assert metrics["top3_acc"] >= 0.75

    ckpt = tmp_path / "moe.pt"
    save_moe(model, ckpt, metrics)
    restored, loaded_metrics = load_moe(ckpt)

    assert restored.object_names == model.object_names
    assert loaded_metrics["top1_acc"] == metrics["top1_acc"]
    r_orig = model.predict_ranked(ds.curves[0], ds.contexts[0])
    r_rest = restored.predict_ranked(ds.curves[0], ds.contexts[0])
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


def test_rune_separability_gate_thresholds() -> None:
    from types import SimpleNamespace

    from eval.rune_separability import check_acceptance, format_gate, gate_failed
    from src.gen.labeler.label import WindowLabel

    def rows(case_name: str, verdicts: list[WindowLabel]) -> list[SimpleNamespace]:
        return [SimpleNamespace(case_name=case_name, verdict=v) for v in verdicts]

    rune, undet, inv = WindowLabel.RUNE, WindowLabel.UNDERDETERMINED, WindowLabel.INVALID
    results = {
        10: rows("good", [rune] * 9 + [undet]),
        25: rows("bad", [inv] * 3 + [rune] * 7) + rows("low", [undet] * 5 + [rune] * 5),
    }
    gate = {
        (r.n_pts, r.case_name): r for r in check_acceptance(results, min_rune=0.8, max_invalid=0.1)
    }
    assert gate[(10, "good")].ok
    assert not gate[(25, "bad")].invalid_ok
    assert not gate[(25, "low")].rune_ok
    assert gate[(25, "low")].invalid_ok
    assert gate_failed(tuple(gate.values()))
    assert "FAIL" in format_gate(tuple(gate.values()))

    relaxed = check_acceptance(results, min_rune=0.0, max_invalid=0.35)
    assert not gate_failed(relaxed)
