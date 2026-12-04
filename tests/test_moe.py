"""Unit tests for the agnostic regime-routed ObjectMoE and symmetric dataset."""

import numpy as np

from retrofit.ml import ObjectMoE, generate_symmetric_dataset, train_moe_from_dataset
from retrofit.objects import DampedWave, Exponential, Hill, Linear, Logistic, Pulse


def test_moe_dynamically_sizes_to_arbitrary_object_sets() -> None:
    m3 = ObjectMoE(["Linear", "Pulse", "DampedWave"])
    m7 = ObjectMoE(["A", "B", "C", "D", "E", "F", "G"])

    assert len(m3.experts) == 3
    assert len(m7.experts) == 7

    c = np.zeros((2, 6, 64), dtype=np.float32)
    ctx = np.zeros((2, 12), dtype=np.float32)
    import torch

    logits3, reg3 = m3(torch.from_numpy(c), torch.from_numpy(ctx))
    logits7, reg7 = m7(torch.from_numpy(c), torch.from_numpy(ctx))

    assert logits3.shape == (2, 3)
    assert reg3.shape == (2, 4)
    assert logits7.shape == (2, 7)
    assert reg7.shape == (2, 4)


def test_symmetric_dataset_and_moe_heldout_accuracy() -> None:
    objs = [Linear(), Exponential(), Logistic(), Hill(), Pulse(), DampedWave()]
    ds = generate_symmetric_dataset(objs, samples_per_object=35, seed=11)

    counts = np.bincount(ds.labels)
    assert np.all(counts == 35)
    assert ds.object_names == tuple(o.name for o in objs)

    model, metrics = train_moe_from_dataset(ds, epochs=28, lr=2e-3, seed=11)
    assert len(model.experts) == len(objs)
    assert metrics["top3_acc"] >= 0.75
    assert metrics["router_entropy"] > 0.25
