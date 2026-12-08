"""Symmetric synthetic string-Curve dataset generator for ObjectMoE."""

import math
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from lib.curve.builder import build_curve
from lib.io.contract import build_trace
from lib.objects.base import Object
from lib.runes import Rune, XAxis, YAxis
from src.model.features import extract_curve_features

OBJECT_TO_RUNE: dict[str, Rune] = {
    "Linear": Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False),
    "Exponential": Rune(YAxis.LOG, XAxis.PLAIN, 1, False),
    "BiExponential": Rune(YAxis.LOG, XAxis.PLAIN, 2, False),
    "Logistic": Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False),
    "Hill": Rune(YAxis.LOGIT, XAxis.LOG, 1, False),
    "Sqrt": Rune(YAxis.LOG, XAxis.LOG, 1, False),
    "Log": Rune(YAxis.PLAIN, XAxis.LOG, 1, False),
    "Pulse": Rune(YAxis.LOG, XAxis.PLAIN, 2, False),
}


@dataclass(frozen=True, slots=True)
class SymmetricDataset:
    """Balanced string-Curve feature tensors paired with dynamic object_names."""

    curves: np.ndarray
    contexts: np.ndarray
    labels: np.ndarray
    object_names: tuple[str, ...]
    soft_targets: np.ndarray | None = None
    identifiable: np.ndarray | None = None
    verdicts: tuple[str, ...] | None = None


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
    args: tuple[int, Object, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    label_idx, obj, samples_per_object, seed_int = args
    rng = np.random.default_rng(seed_int)
    curves: list[np.ndarray] = []
    contexts: list[np.ndarray] = []

    while len(curves) < samples_per_object:
        n_pts = int(rng.integers(7, 26))
        t = _sample_timestamps(rng, n_pts)
        y_clean = obj.sample_synthetic(rng, t)
        if not np.all(np.isfinite(y_clean)) or float(np.max(y_clean)) <= 1e-8:
            continue

        noise_frac = float(rng.uniform(0.005, 0.050))
        amp = max(float(np.ptp(y_clean)), 0.1 * float(np.max(y_clean)))
        y_noisy = np.maximum(y_clean + rng.normal(0.0, noise_frac * amp, size=n_pts), 0.0)
        if float(np.max(y_noisy)) <= 1e-8:
            continue

        try:
            trace = build_trace(t, y_noisy)
            curve_obj = build_curve(trace)
            curve, context = extract_curve_features(curve_obj)
        except Exception:
            continue

        curves.append(curve)
        contexts.append(context)

    labels = np.full(samples_per_object, label_idx, dtype=np.int64)
    return np.stack(curves, axis=0), np.stack(contexts, axis=0), labels


def generate_symmetric_dataset(
    objects: Sequence[Object],
    *,
    samples_per_object: int = 250,
    seed: int = 0,
    grid_size: int = 64,
    n_jobs: int = 1,
) -> SymmetricDataset:
    """Generate exactly samples_per_object noisy sparse string-Curve examples for every Object."""
    del grid_size  # Curve features use canonical arc-length resampling (N_SAMPLES = 64).
    if not objects:
        raise ValueError("objects must be non-empty")
    if samples_per_object < 1:
        raise ValueError("samples_per_object must be >= 1")

    object_names = tuple(obj.name for obj in objects)
    child_seeds = np.random.SeedSequence(seed).spawn(len(objects))

    workers = (os.cpu_count() or 1) if n_jobs < 0 else max(1, n_jobs)
    # Split each Object's budget across workers so a large machine is actually used
    # (one process per Object would cap parallelism at the catalog size).
    n_chunks = max(1, int(math.ceil(workers / len(objects))))
    tasks: list[tuple[int, Object, int, int]] = []
    for idx, (obj, cs) in enumerate(zip(objects, child_seeds, strict=True)):
        bounds = np.linspace(0, samples_per_object, n_chunks + 1).round().astype(int)
        for size, sub_seed in zip(np.diff(bounds), cs.spawn(n_chunks), strict=True):
            if int(size) > 0:
                tasks.append((idx, obj, int(size), int(sub_seed.generate_state(1)[0])))

    workers = min(workers, len(tasks))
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
        object_names=object_names,
    )
