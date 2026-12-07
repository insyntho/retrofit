"""Symmetric synthetic Curve dataset generator with optional rival-fit labeler verdicts."""

import math
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from retrofit.curve.builder import build_curve
from retrofit.generator.types import ShapeType
from retrofit.io.contract import build_trace
from retrofit.labeler.label import LabeledWindow, WindowLabel, label_window, observations
from retrofit.ml.features import extract_curve_features, infer_curve_regime
from retrofit.objects.base import Object

OBJECT_TO_SHAPE_TYPE: dict[str, ShapeType] = {
    "Linear": ShapeType.LINEAR,
    "Exponential": ShapeType.EXPONENTIAL,
    "BiExponential": ShapeType.BIEXPONENTIAL,
    "MichaelisMenten": ShapeType.MICHAELIS_MENTEN,
    "Logistic": ShapeType.LOGISTIC,
    "Hill": ShapeType.HILL,
    "Sqrt": ShapeType.SQRT,
    "Log": ShapeType.LOG,
    "Pulse": ShapeType.PULSE,
    "DampedWave": ShapeType.DAMPED_WAVE,
}


@dataclass(frozen=True, slots=True)
class SymmetricDataset:
    """Balanced Curve tensors paired with dynamic object_names and optional labeler verdicts."""

    curves: np.ndarray
    contexts: np.ndarray
    labels: np.ndarray
    regimes: np.ndarray
    object_names: tuple[str, ...]
    soft_targets: np.ndarray | None = None
    identifiable: np.ndarray | None = None
    verdicts: tuple[str, ...] | None = None


def soft_targets_from_label_window(
    lw: LabeledWindow,
    object_names: Sequence[str],
    target_idx: int,
) -> tuple[np.ndarray, float]:
    """Convert a rival-fit LabeledWindow into (soft_target_probs, is_identifiable).

    - When ``lw.label == TYPE``: ``is_identifiable = 1.0`` and Akaike weights concentrate on
      the target (with honest residual mass on any runner-up).
    - When ``lw.label == UNDERDETERMINED``: ``is_identifiable = 0.0`` and mass spreads across
      the plausible contenders (via Akaike weights when finite, or uniform over contenders when
      too few dots leave AICc undefined), so training does not reward memorizing generator quirks.
    - When ``lw.label == INVALID``: ``is_identifiable = 0.0``; if a rival genuinely fits the
      noisy dots better, soft targets follow the empirical Akaike weights on those dots (or
      uniform over evaluated contenders on target misfit).
    """
    n_cls = len(object_names)
    shape_to_idx = {
        OBJECT_TO_SHAPE_TYPE[name]: i
        for i, name in enumerate(object_names)
        if name in OBJECT_TO_SHAPE_TYPE
    }
    probs = np.zeros(n_cls, dtype=np.float32)
    is_ident = 1.0 if lw.label is WindowLabel.TYPE else 0.0

    if not lw.fits:
        probs[:] = 1.0 / n_cls
        return probs, 0.0

    eval_idx: list[int] = []
    eval_aicc: list[float] = []
    for fit in lw.fits:
        idx = shape_to_idx.get(fit.shape_type)
        if idx is not None:
            eval_idx.append(idx)
            eval_aicc.append(float(fit.aicc))

    if not eval_idx:
        probs[target_idx] = 1.0
        return probs, is_ident

    arr = np.asarray(eval_aicc, dtype=np.float64)
    finite = np.isfinite(arr)
    if lw.reason == "target-misfit" or not np.any(finite):
        # Either target failed to fit or AICc is undefined for all contenders: spread uniformly.
        for idx in eval_idx:
            probs[idx] += 1.0 / len(eval_idx)
        return probs, 0.0

    if lw.label is WindowLabel.UNDERDETERMINED and not np.all(finite):
        # Some higher-parameter contender has undefined AICc -> cannot rule it out.
        for idx in eval_idx:
            probs[idx] += 1.0 / len(eval_idx)
        return probs, 0.0

    min_aicc = float(np.min(arr[finite]))
    raw = np.zeros_like(arr)
    raw[finite] = np.exp(-0.5 * np.clip(arr[finite] - min_aicc, 0.0, 100.0))
    total = float(np.sum(raw))
    weights = raw / total if total > 0.0 else np.ones_like(raw) / raw.size
    for idx, w in zip(eval_idx, weights, strict=True):
        probs[idx] += float(w)
    s = float(np.sum(probs))
    if s > 0.0 and math.isfinite(s):
        probs /= s
    else:
        probs[target_idx] = 1.0
    return probs, is_ident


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
    args: tuple[int, Object, int, int, tuple[str, ...], bool],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    list[str] | None,
]:
    label_idx, obj, samples_per_object, seed_int, object_names, use_labeler = args
    rng = np.random.default_rng(seed_int)
    curves: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    regimes: list[int] = []
    soft_list: list[np.ndarray] = []
    ident_list: list[float] = []
    verdict_list: list[str] = []

    stype = OBJECT_TO_SHAPE_TYPE.get(obj.name)
    avail_shapes = tuple(
        OBJECT_TO_SHAPE_TYPE[n] for n in object_names if n in OBJECT_TO_SHAPE_TYPE
    )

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
            regime = infer_curve_regime(curve_obj)
        except Exception:
            continue

        if use_labeler and stype is not None:
            sigma_u = noise_frac * amp / max(float(trace.scale.y_scale), 1e-12)
            tau_obs, u_obs = observations(trace)
            neighbors = tuple(s for s in avail_shapes if s != stype)
            lw = label_window(
                tau_obs, u_obs, stype, 0.0, 1.0, noise=sigma_u, neighbors=neighbors
            )
            soft_p, is_ident = soft_targets_from_label_window(lw, object_names, label_idx)
            soft_list.append(soft_p)
            ident_list.append(is_ident)
            verdict_list.append(str(lw.label))

        curves.append(curve)
        contexts.append(context)
        regimes.append(regime)

    labels = np.full(samples_per_object, label_idx, dtype=np.int64)
    return (
        np.stack(curves, axis=0),
        np.stack(contexts, axis=0),
        labels,
        np.asarray(regimes, dtype=np.int64),
        np.stack(soft_list, axis=0) if soft_list else None,
        np.asarray(ident_list, dtype=np.float32) if ident_list else None,
        verdict_list if verdict_list else None,
    )


def generate_symmetric_dataset(
    objects: Sequence[Object],
    *,
    samples_per_object: int = 250,
    seed: int = 0,
    grid_size: int = 64,
    n_jobs: int = 1,
    use_labeler: bool = False,
) -> SymmetricDataset:
    """Generate exactly samples_per_object noisy sparse Curve examples for every Object."""
    del grid_size  # Curve features use canonical arc-length resampling (N_SAMPLES = 64).
    if not objects:
        raise ValueError("objects must be non-empty")
    if samples_per_object < 1:
        raise ValueError("samples_per_object must be >= 1")

    object_names = tuple(obj.name for obj in objects)
    child_seeds = np.random.SeedSequence(seed).spawn(len(objects))
    tasks = [
        (idx, obj, samples_per_object, int(cs.generate_state(1)[0]), object_names, use_labeler)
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

    has_soft = all(c[4] is not None for c in chunks)
    has_ident = all(c[5] is not None for c in chunks)
    has_verd = all(c[6] is not None for c in chunks)

    return SymmetricDataset(
        curves=np.concatenate([c[0] for c in chunks], axis=0),
        contexts=np.concatenate([c[1] for c in chunks], axis=0),
        labels=np.concatenate([c[2] for c in chunks], axis=0),
        regimes=np.concatenate([c[3] for c in chunks], axis=0),
        object_names=object_names,
        soft_targets=np.concatenate([c[4] for c in chunks if c[4] is not None], axis=0)
        if has_soft
        else None,
        identifiable=np.concatenate([c[5] for c in chunks if c[5] is not None], axis=0)
        if has_ident
        else None,
        verdicts=tuple(v for c in chunks if c[6] is not None for v in c[6]) if has_verd else None,
    )
