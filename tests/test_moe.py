"""Unit tests for the Curve-based ObjectMoE, abstention head, and symmetric dataset."""

from pathlib import Path

import numpy as np
import torch

from retrofit.ml import (
    N_CONTEXT_FEATURES,
    N_CURVE_CHANNELS,
    N_SAMPLES,
    ObjectMoE,
    generate_symmetric_dataset,
    load_moe,
    save_moe,
    train_moe_from_dataset,
)
from retrofit.objects import DampedWave, Exponential, Hill, Linear, Logistic, Pulse


def test_moe_dynamically_sizes_and_outputs_verdicts(tmp_path: Path) -> None:
    m3 = ObjectMoE(["Linear", "Pulse", "DampedWave"])
    m7 = ObjectMoE(["A", "B", "C", "D", "E", "F", "G"])

    assert len(m3.experts) == 3
    assert len(m7.experts) == 7

    c = np.zeros((2, N_CURVE_CHANNELS, N_SAMPLES), dtype=np.float32)
    ctx = np.zeros((2, N_CONTEXT_FEATURES), dtype=np.float32)

    logits3, reg3, ident3 = m3.forward_with_ident(torch.from_numpy(c), torch.from_numpy(ctx))
    logits7, reg7 = m7(torch.from_numpy(c), torch.from_numpy(ctx))

    assert logits3.shape == (2, 3)
    assert reg3.shape == (2, 4)
    assert ident3.shape == (2,)
    assert logits7.shape == (2, 7)
    assert reg7.shape == (2, 4)

    # Abstention threshold = 1.1 forces underdetermined with >= 2 contenders.
    pred_u = m3.predict_verdict(c[0], ctx[0], abstain_threshold=1.1)
    assert pred_u.status == "underdetermined"
    assert len(pred_u.contenders) >= 2
    assert pred_u.top_object == pred_u.contenders[0]

    # Checkpoint round-trip preserves built-in normalization buffers.
    m3.set_normalization(
        np.full((1, N_CURVE_CHANNELS, 1), 0.5, dtype=np.float32),
        np.full((1, N_CURVE_CHANNELS, 1), 2.0, dtype=np.float32),
        np.full((1, N_CONTEXT_FEATURES), 0.25, dtype=np.float32),
        np.full((1, N_CONTEXT_FEATURES), 1.5, dtype=np.float32),
    )
    ckpt = save_moe(m3, tmp_path / "moe.pt", {"top1_acc": 0.9})
    loaded, metrics = load_moe(ckpt)
    assert metrics["top1_acc"] == 0.9
    assert torch.allclose(loaded.encoder.ch_mean, m3.encoder.ch_mean)
    assert torch.allclose(loaded.encoder.ctx_std, m3.encoder.ctx_std)


def test_symmetric_dataset_and_moe_heldout_accuracy() -> None:
    objs = [Linear(), Exponential(), Logistic(), Hill(), Pulse(), DampedWave()]
    ds = generate_symmetric_dataset(objs, samples_per_object=35, seed=11)

    counts = np.bincount(ds.labels)
    assert np.all(counts == 35)
    assert ds.curves.shape == (35 * len(objs), N_CURVE_CHANNELS, N_SAMPLES)
    assert ds.contexts.shape == (35 * len(objs), N_CONTEXT_FEATURES)
    assert ds.object_names == tuple(o.name for o in objs)

    model, metrics = train_moe_from_dataset(ds, epochs=28, lr=2e-3, seed=11)
    assert len(model.experts) == len(objs)
    assert metrics["top3_acc"] >= 0.75
    assert metrics["router_entropy"] > 0.25
