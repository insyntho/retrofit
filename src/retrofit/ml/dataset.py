"""Strictly symmetric synthetic training dataset generator over any sequence of Objects."""

import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from retrofit.io.contract import build_trace
from retrofit.ml.features import extract_window_features, infer_geometry_regime
from retrofit.objects.base import Object
from retrofit.scanner.scan import scan_trace


@dataclass(frozen=True, slots=True)
class SymmetricDataset:
    """Balanced training/validation tensors paired with dynamic object_names."""

    curves: np.ndarray
    contexts: np.ndarray
    labels: np.ndarray
    regimes: np.ndarray
    object_names: tuple[str, ...]


def _sample_timestamps(rng: np.random.Generator, n_pts: int) -> np.ndarray:
    t0 = float(rng.uniform(0.0, 5.0))
    span = float(10.0 ** rng.uniform(0.6, 2.2))
    grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    jitter = rng.uniform(-0.28 / n_pts, 0.28 / n_pts, size=n_pts)
    jitter[0] = 0.0
    jitter[-1] = 0.0
    tau = np.sort(np.clip(grid + jitter, 0.0, 1.0))
    return t0 + tau * span


def _generate_object_chunk(
    args: tuple[int, Object, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    label_idx, obj, samples_per_object, seed_int, grid_size = args
    rng = np.random.default_rng(seed_int)
    curves: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    regimes: list[int] = []

    while len(curves) < samples_per_object:
        n_pts = int(rng.integers(9, 28))
        t = _sample_timestamps(rng, n_pts)
        y_clean = obj.sample_synthetic(rng, t)
        if not np.all(np.isfinite(y_clean)) or float(np.max(y_clean)) <= 1e-8:
            continue

        noise_frac = float(rng.uniform(0.005, 0.055))
        amp = max(float(np.ptp(y_clean)), 0.1 * float(np.max(y_clean)))
        y_noisy = np.maximum(y_clean + rng.normal(0.0, noise_frac * amp, size=n_pts), 0.0)
        if float(np.max(y_noisy)) <= 1e-8:
            continue

        trace = build_trace(t, y_noisy)
        scan = scan_trace(trace, grid_size=grid_size)
        curve, context = extract_window_features(scan)
        regime = infer_geometry_regime(scan)

        curves.append(curve)
        contexts.append(context)
        regimes.append(regime)

    labels = np.full(samples_per_object, label_idx, dtype=np.int64)
    return (
        np.stack(curves, axis=0),
        np.stack(contexts, axis=0),
        labels,
        np.asarray(regimes, dtype=np.int64),
    )


def generate_symmetric_dataset(
    objects: Sequence[Object],
    *,
    samples_per_object: int = 250,
    seed: int = 0,
    grid_size: int = 64,
    n_jobs: int = 1,
) -> SymmetricDataset:
    """Generate exactly samples_per_object noisy sparse examples for every Object."""
    if not objects:
        raise ValueError("objects must be non-empty")
    if samples_per_object < 1:
        raise ValueError("samples_per_object must be >= 1")

    child_seeds = np.random.SeedSequence(seed).spawn(len(objects))
    tasks = [
        (idx, obj, samples_per_object, int(cs.generate_state(1)[0]), grid_size)
        for idx, (obj, cs) in enumerate(zip(objects, child_seeds, strict=True))
    ]

    workers = (os.cpu_count() or 1) if n_jobs < 0 else max(1, n_jobs)
    workers = min(workers, len(objects))
    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            chunks = list(pool.map(_generate_object_chunk, tasks))
    else:
        chunks = [_generate_object_chunk(task) for task in tasks]

    return SymmetricDataset(
        curves=np.concatenate([c[0] for c in chunks], axis=0),
        contexts=np.concatenate([c[1] for c in chunks], axis=0),
        labels=np.concatenate([c[2] for c in chunks], axis=0),
        regimes=np.concatenate([c[3] for c in chunks], axis=0),
        object_names=tuple(obj.name for obj in objects),
    )
