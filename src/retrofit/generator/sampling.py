"""Realistic timestamp sampling and replicate noise injection for synthetic trace generation."""

import numpy as np

from retrofit.generator.types import SamplingStyle
from retrofit.types import FloatArray


def _strictly_increasing_tau(tau: FloatArray) -> FloatArray:
    out = np.sort(np.clip(tau, 0.0, 1.0))
    out[0] = 0.0
    out[-1] = 1.0
    # Enforce minimum spacing between adjacent samples so finite-time steps never collapse
    min_step = 0.004
    for i in range(1, out.size - 1):
        if out[i] <= out[i - 1] + min_step:
            out[i] = out[i - 1] + min_step
    for i in range(out.size - 2, 0, -1):
        if out[i] >= out[i + 1] - min_step:
            out[i] = out[i + 1] - min_step
    if not np.all(np.diff(out) > 1e-4):
        return np.linspace(0.0, 1.0, out.size, dtype=np.float64)
    return out


def sample_timestamps(rng: np.random.Generator, style: SamplingStyle) -> tuple[FloatArray, int]:
    """Sample strictly increasing timestamps (n >= 8) and replicate column count."""
    t0 = float(rng.uniform(0.0, 5.0))
    span = float(10.0 ** rng.uniform(0.6, 2.2))

    if style is SamplingStyle.UNIFORM_JITTER:
        n_pts = int(rng.integers(9, 27))
        grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        jitter = rng.uniform(-0.28 / n_pts, 0.28 / n_pts, size=n_pts)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        tau = _strictly_increasing_tau(grid + jitter)
        n_rep = 1
    elif style is SamplingStyle.FRONT_LOADED:
        n_pts = int(rng.integers(9, 21))
        r0 = float(rng.uniform(0.008, 0.030))
        geom = np.geomspace(r0, 1.0, n_pts - 1, dtype=np.float64)
        tau = np.concatenate([[0.0], geom])
        jitter = rng.normal(0.0, 0.06, size=n_pts) * tau
        jitter[0] = 0.0
        jitter[-1] = 0.0
        tau = _strictly_increasing_tau(tau + jitter)
        n_rep = 1
    elif style is SamplingStyle.CLUSTERED_GAP:
        n_pts = int(rng.integers(10, 23))
        gap_start = float(rng.uniform(0.18, 0.55))
        gap_width = float(rng.uniform(0.24, 0.40))
        gap_end = min(0.92, gap_start + gap_width)
        n_left = max(4, int(round((n_pts - 2) * gap_start / (1.0 - (gap_end - gap_start)))))
        n_left = min(n_left, n_pts - 4)
        n_right = n_pts - n_left
        left = np.linspace(0.0, gap_start, n_left, dtype=np.float64)
        right = np.linspace(gap_end, 1.0, n_right, dtype=np.float64)
        tau = _strictly_increasing_tau(np.concatenate([left, right]))
        n_rep = 1
    else:
        n_pts = int(rng.integers(8, 17))
        if rng.random() < 0.45:
            r0 = float(rng.uniform(0.010, 0.030))
            tau = np.concatenate([[0.0], np.geomspace(r0, 1.0, n_pts - 1, dtype=np.float64)])
        else:
            grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
            jitter = rng.uniform(-0.22 / n_pts, 0.22 / n_pts, size=n_pts)
            jitter[0] = 0.0
            jitter[-1] = 0.0
            tau = grid + jitter
        tau = _strictly_increasing_tau(tau)
        n_rep = int(rng.integers(2, 5))

    return t0 + tau * span, n_rep


def add_observation_noise(
    rng: np.random.Generator,
    y_clean: FloatArray,
    *,
    noise_frac: float,
    n_replicates: int = 1,
) -> FloatArray:
    """Inject Gaussian measurement noise scaled to observed amplitude with non-negative floor."""
    amp = max(float(np.ptp(y_clean)), 0.1 * float(np.max(y_clean)), 1e-6)
    sigma = float(noise_frac) * amp
    if n_replicates <= 1:
        noisy = y_clean + rng.normal(0.0, sigma, size=y_clean.size)
        return np.maximum(noisy, 0.0)

    noisy_2d = y_clean[:, None] + rng.normal(0.0, sigma, size=(y_clean.size, n_replicates))
    return np.maximum(noisy_2d, 0.0)
