"""CPU-vs-GPU featurization parity, GPU synthetic generator, and Helium training smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from lib.gauge import make_gauge
from lib.grammar import is_valid_sequence
from lib.logsig import chunked_logsig_d3, object_path
from lib.object_field import build_object
from src.model.helium.gpu_object import featurize_batch
from src.model.helium.gpu_synth import GPUSynthGenerator
from src.model.helium.net import HeliumConfig, HeliumModel
from src.model.helium.train import TrainConfig, train_helium

ROOT = Path(__file__).resolve().parents[1]


def test_gpu_object_exact_cpu_parity() -> None:
    """gpu_object.featurize_batch must match lib/object_field + lib/logsig to < 1e-5."""
    rng = np.random.default_rng(123)
    raw_curves = [
        # Case II, N=25 exponential decay
        (np.linspace(0.0, 10.0, 25), np.exp(-0.35 * np.linspace(0.0, 10.0, 25)), False),
        # Case I, N=24 measured (+1 anchor = 25) Bateman
        (
            np.linspace(0.3, 12.0, 24),
            4.0
            * (
                np.exp(-0.2 * np.linspace(0.3, 12.0, 24))
                - np.exp(-1.1 * np.linspace(0.3, 12.0, 24))
            ),
            True,
        ),
        # Sparse N=6 noisy sigmoid
        (
            np.array([0.0, 1.0, 2.5, 4.0, 6.0, 8.0]),
            1.0 / (1.0 + np.exp(-(np.array([0.0, 1.0, 2.5, 4.0, 6.0, 8.0]) - 3.0))),
            False,
        ),
        # Theorem 1 zero-tail LOD curve
        (np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.0, 0.0, 0.0, 0.0]), False),
        # Dense N=45 noisy damped wave
        (
            np.linspace(0.0, 8.0, 45),
            np.maximum(
                0.0,
                1.2
                + np.exp(-0.25 * np.linspace(0.0, 8.0, 45))
                * np.cos(2.5 * np.linspace(0.0, 8.0, 45))
                + 0.03 * rng.standard_normal(45),
            ),
            False,
        ),
    ]

    gauges = [make_gauge(t, y, infer_origin=want_orig) for t, y, want_orig in raw_curves]
    cpu_objs = [build_object(g) for g in gauges]

    bsz = len(gauges)
    n_max = 50
    t_pad = torch.full((bsz, n_max), float("nan"), dtype=torch.float32)
    y_pad = torch.full((bsz, n_max), float("nan"), dtype=torch.float32)
    mask = torch.zeros((bsz, n_max), dtype=torch.bool)
    origin = torch.zeros((bsz,), dtype=torch.bool)

    for i, g in enumerate(gauges):
        n = len(g.t)
        t_pad[i, :n] = torch.from_numpy(g.t.astype(np.float32))
        y_pad[i, :n] = torch.from_numpy(g.y.astype(np.float32))
        mask[i, :n] = True
        origin[i] = g.origin_anchored

    gpu_feats = featurize_batch(t_pad, y_pad, mask, origin, m=128, n_chunks=32)

    for i, obj in enumerate(cpu_objs):
        c_ls, g_ls = chunked_logsig_d3(object_path(obj), n_chunks=32)
        assert float(np.max(np.abs(gpu_feats["f"][i].numpy() - obj.f))) < 1e-5
        assert float(np.max(np.abs(gpu_feats["sigma"][i].numpy() - obj.sigma))) < 1e-5
        assert float(np.max(np.abs(gpu_feats["chunk_logsig"][i].numpy() - c_ls))) < 1e-5
        assert float(np.max(np.abs(gpu_feats["global_logsig"][i].numpy() - g_ls))) < 1e-5


def test_gpu_synth_axioms_and_sample_distribution() -> None:
    """GPUSynthGenerator must obey Axioms A1-A4, N in [5, 50], and valid G_norm tokens."""
    synth = GPUSynthGenerator(device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(7)
    batch = synth.sample_batch(64, generator=gen)

    t = batch["t"]
    y = batch["y"]
    mask = batch["mask"]
    n_pts = batch["n_points"]
    tokens = batch["target_tokens"]

    assert int(n_pts.min().item()) >= 5
    assert int(n_pts.max().item()) <= 50
    assert float(y[mask].min().item()) >= 0.0
    assert torch.isfinite(t[mask]).all()
    assert torch.isfinite(y[mask]).all()

    for i in range(64):
        ni = int(n_pts[i].item())
        ti = t[i, :ni].numpy()
        assert np.all(np.diff(ti) > 0.0)
        assert is_valid_sequence(tokens[i].tolist())


def test_helium_model_train_and_colab_bundle_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Both repo train_helium() and standalone colab/train_helium_a100.py save compatible ckpts."""
    # 1. Repo trainer 2-step smoke run
    repo_ckpt = tmp_path / "repo_smoke.pt"
    cfg = TrainConfig.from_preset(
        "fast",
        model_size="small",
        steps=2,
        batch_size=8,
        val_samples=8,
        eval_every=2,
        save_every=2,
        log_every=1,
        use_compile=False,
        use_amp=False,
        device="cpu",
        out=str(repo_ckpt),
    )
    summary = train_helium(cfg)
    assert Path(summary["out"]).exists()

    model, extra = HeliumModel.load_checkpoint(repo_ckpt, device="cpu")
    assert isinstance(model.cfg, HeliumConfig)
    assert extra["step"] == 2

    # 2. Standalone Colab script isolated from repo PYTHONPATH
    colab_ckpt = tmp_path / "colab_smoke.pt"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "colab" / "train_helium_a100.py"),
            "--preset",
            "fast",
            "--model-size",
            "small",
            "--steps",
            "2",
            "--batch-size",
            "8",
            "--val-samples",
            "8",
            "--eval-every",
            "2",
            "--save-every",
            "2",
            "--log-every",
            "1",
            "--no-compile",
            "--no-amp",
            "--device",
            "cpu",
            "--out",
            str(colab_ckpt),
        ],
        cwd=tmp_path,
        check=True,
    )
    colab_model, colab_extra = HeliumModel.load_checkpoint(colab_ckpt, device="cpu")
    assert colab_model.num_parameters() == model.num_parameters()
    assert colab_extra["step"] == 2

    # Verify beam inference returns valid canonical G_norm sequences
    synth = GPUSynthGenerator(device="cpu")
    raw = synth.sample_batch(4)
    feats = featurize_batch(raw["t"], raw["y"], raw["mask"], raw["origin_anchored"])
    pred = colab_model.predict_beam(
        feats["chunk_logsig"],
        feats["global_logsig"],
        feats["boundary_feats"],
        beam_size=6,
    )
    assert len(pred["beams"]) == 4
    for hyps in pred["beams"]:
        assert len(hyps) >= 1
        assert sum(p for _, p in hyps) <= 1.0 + 1e-5
        for body, _ in hyps:
            assert is_valid_sequence(body)
