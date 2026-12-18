"""Procedural Geometric Survival Arena (zero ODE template memorization).

Generates wildly diverse positive-quadrant trajectories in canonical ``[0, 1]^2``
coordinates across 8 physical regimes:
1. Random smooth spline / Fourier shapes (arbitrary smooth trajectories)
2. Steep boundary-curvature decays & rises (``f''(0) != 0``)
3. Unseen masked peaks (peak dots dropped so inertia must arch through them)
4. Zero-floor cliffs & flat LOD zero tails (anti-ringing + hard ``y >= 0`` floor)
5. Sharp C0 regime switches (continuous slope discontinuities)
6. Sparse multi-turn smooth oscillations
7. Noisy straight lines & noisy smooth curves (organism sees noisy dots, scored on truth)
8. Log-spaced steep-rise + long-tail trajectories (PK-style 100x spacing jumps)

Because organisms are tiny causal local reflexes evaluated on masked hidden dots
and physical survival rules across arbitrary procedural geometries, memorizing
parametric curve templates is impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

EVAL_GRID: np.ndarray = np.linspace(0.0, 1.0, 96, dtype=np.float64)


@dataclass(frozen=True)
class ArenaTrack:
    """Single dimensionless survival track in ``[0, 1]^2``."""

    name: str
    regime: str
    tau: np.ndarray  # [N] visible joint timestamps in [0, 1]
    yn: np.ndarray  # [N] visible joint heights (may include noise)
    origin_anchored: bool
    grid: np.ndarray  # [G] dense evaluation timestamps
    y_true: np.ndarray  # [G] true clean curve on ``grid``
    hidden_tau: np.ndarray  # [H] masked checkpoint timestamps (unseen by organism!)
    hidden_y: np.ndarray  # [H] true heights at hidden checkpoints
    expected_hinges: int  # 0 for smooth curves, 1 for C0 switch / hard floor cliff
    expected_inflections: int  # approximate true inflections of ``y_true``
    is_noisy: bool
    zero_mask: np.ndarray  # [G] bool: True where true curve is flat y == 0
    kink_tau: float | None = None


def _count_true_inflections(grid: np.ndarray, y: np.ndarray) -> int:
    d1 = np.gradient(y, grid)
    d2 = np.gradient(d1, grid)
    scale = max(float(np.max(np.abs(d2))), 1.0)
    thresh = 0.05 * scale
    signs = np.where(d2 > thresh, 1, np.where(d2 < -thresh, -1, 0))
    nz = signs[signs != 0]
    return int(np.sum(nz[1:] != nz[:-1])) if nz.size > 1 else 0


def _sample_irregular_tau(
    rng: np.random.Generator, n: int, *, log_skew: bool = False
) -> np.ndarray:
    if log_skew:
        u = np.sort(rng.uniform(0.0, 1.0, size=n - 2))
        p = float(rng.uniform(1.8, 3.2))
        inner = u**p
    else:
        gaps = rng.gamma(shape=2.2, scale=1.0, size=n - 1)
        cum = np.cumsum(gaps)
        inner = cum[:-1] / cum[-1]
    tau = np.concatenate(([0.0], inner, [1.0]))
    # Ensure minimum spacing so adjacent joints never coincide.
    for i in range(1, n):
        if tau[i] - tau[i - 1] < 0.012:
            tau[i] = min(1.0, tau[i - 1] + 0.012)
    tau[-1] = 1.0
    for i in range(n - 2, 0, -1):
        if tau[i + 1] - tau[i] < 0.012:
            tau[i] = max(0.0, tau[i + 1] - 0.012)
    return tau


def _normalize_track(
    y_vis: np.ndarray,
    y_grid: np.ndarray,
    y_hid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_max = max(float(np.max(y_vis)), 1e-8)
    return (
        np.maximum(y_vis / y_max, 0.0),
        np.maximum(y_grid / y_max, 0.0),
        np.maximum(y_hid / y_max, 0.0),
    )


def _gen_random_smooth(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    k_ctrl = int(rng.integers(4, 8))
    x_ctrl = np.linspace(0.0, 1.0, k_ctrl)
    y_ctrl = rng.uniform(0.05, 1.0, size=k_ctrl)
    if rng.random() < 0.4:
        y_ctrl[0] = 0.0
    fn = PchipInterpolator(x_ctrl, y_ctrl)
    # Add gentle smooth Fourier harmonic so shape isn't purely PCHIP.
    amp = float(rng.uniform(0.0, 0.14))
    freq = float(rng.uniform(1.0, 2.5))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    def eval_fn(x: np.ndarray) -> np.ndarray:
        raw = np.asarray(fn(x), dtype=np.float64) + amp * np.sin(
            2.0 * np.pi * freq * x + phase
        )
        return np.maximum(raw - min(0.0, float(np.min(raw))), 0.0)

    n_all = int(rng.integers(7, 14))
    tau_all = _sample_irregular_tau(rng, n_all)
    y_all = eval_fn(tau_all)
    y_grid = eval_fn(grid)

    # Mask 1-2 interior dots as hidden checkpoints.
    n_hid = int(rng.integers(1, min(3, n_all - 3)))
    hid_idx = np.sort(rng.choice(np.arange(1, n_all - 1), size=n_hid, replace=False))
    vis_mask = np.ones(n_all, dtype=bool)
    vis_mask[hid_idx] = False

    tau_vis = tau_all[vis_mask]
    y_vis, y_grid, y_hid = _normalize_track(y_all[vis_mask], y_grid, y_all[hid_idx])
    return ArenaTrack(
        name=f"smooth_{idx}",
        regime="smooth",
        tau=tau_vis,
        yn=y_vis,
        origin_anchored=bool(y_vis[0] == 0.0),
        grid=grid,
        y_true=y_grid,
        hidden_tau=tau_all[hid_idx],
        hidden_y=y_hid,
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
    )


def _gen_boundary_curvature(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    mode = int(rng.integers(0, 3))
    k = float(rng.uniform(2.0, 8.0))
    base = float(rng.uniform(0.0, 0.15))

    def eval_fn(x: np.ndarray) -> np.ndarray:
        if mode == 0:
            return base + np.exp(-k * x)
        if mode == 1:
            return (1.0 - np.exp(-k * x)) + base * (1.0 if rng.random() < 0.3 else 0.0)
        p = float(rng.uniform(1.8, 4.5))
        return base + np.maximum(1.0 - x, 0.0) ** p

    # Re-bind clean closure without rng inside eval_fn.
    if mode == 0:
        fn = lambda x: base + np.exp(-k * x)  # noqa: E731
        orig = False
    elif mode == 1:
        fn = lambda x: 1.0 - np.exp(-k * x)  # noqa: E731
        orig = True
    else:
        p = float(rng.uniform(1.8, 4.5))
        fn = lambda x: base + np.maximum(1.0 - x, 0.0) ** p  # noqa: E731
        orig = False

    n_all = int(rng.integers(6, 11))
    tau_all = _sample_irregular_tau(rng, n_all, log_skew=bool(rng.random() < 0.5))
    y_all = fn(tau_all)
    y_grid = fn(grid)

    hid_idx = np.array([1], dtype=np.int64) if n_all >= 6 else np.array([], dtype=np.int64)
    vis_mask = np.ones(n_all, dtype=bool)
    if hid_idx.size:
        vis_mask[hid_idx] = False

    y_vis, y_grid, y_hid = _normalize_track(
        y_all[vis_mask], y_grid, y_all[hid_idx] if hid_idx.size else np.zeros(0)
    )
    return ArenaTrack(
        name=f"boundary_{idx}",
        regime="boundary",
        tau=tau_all[vis_mask],
        yn=y_vis,
        origin_anchored=orig,
        grid=grid,
        y_true=y_grid,
        hidden_tau=tau_all[hid_idx],
        hidden_y=y_hid,
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
    )


def _gen_unseen_peak(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    peak_type = int(rng.integers(0, 2))
    if peak_type == 0:
        # Asymmetric Bateman / gamma-surge peak (PK-style)
        ke = float(rng.uniform(1.5, 5.0))
        ka = ke * float(rng.uniform(2.0, 8.0))
        fn = lambda x: np.maximum(np.exp(-ke * x) - np.exp(-ka * x), 0.0)  # noqa: E731
        t_peak = float(np.log(ka / ke) / (ka - ke))
        orig = True
    else:
        # Smooth bell / bump peak
        mu = float(rng.uniform(0.22, 0.78))
        sig = float(rng.uniform(0.08, 0.22))
        base = float(rng.uniform(0.0, 0.15))
        fn = lambda x: base + np.exp(-0.5 * ((x - mu) / sig) ** 2)  # noqa: E731
        t_peak = mu
        orig = False

    t_peak = float(np.clip(t_peak, 0.08, 0.85))
    n_vis = int(rng.integers(6, 11))
    # Deliberately straddle the unseen peak with visible dots on left and right!
    gap = float(rng.uniform(0.05, 0.14))
    t_left = max(0.02, t_peak - gap * float(rng.uniform(0.55, 1.0)))
    t_right = min(0.96, t_peak + gap * float(rng.uniform(0.55, 1.0)))
    n_left = max(1, min(n_vis - 3, int(round(n_vis * t_left))))
    n_right = max(1, n_vis - 2 - n_left)
    left_pts = np.linspace(0.0, t_left, n_left + 1)[1:-1] if n_left > 1 else np.zeros(0)
    right_pts = np.linspace(t_right, 1.0, n_right + 1)[1:-1] if n_right > 1 else np.zeros(0)
    tau_vis = np.unique(
        np.concatenate(([0.0], left_pts, [t_left, t_right], right_pts, [1.0]))
    )
    tau_hid = np.array([t_peak], dtype=np.float64)

    y_vis_raw = fn(tau_vis)
    y_grid_raw = fn(grid)
    y_hid_raw = fn(tau_hid)
    y_vis, y_grid, y_hid = _normalize_track(y_vis_raw, y_grid_raw, y_hid_raw)
    return ArenaTrack(
        name=f"peak_{idx}",
        regime="unseen_peak",
        tau=tau_vis,
        yn=y_vis,
        origin_anchored=orig,
        grid=grid,
        y_true=y_grid,
        hidden_tau=tau_hid,
        hidden_y=y_hid,
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
    )


def _gen_zero_floor(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    t_hit = float(rng.uniform(0.25, 0.65))
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Sharp drop to zero (generalization of (0,1),(1,0),(2,0),(3,0))
        fn = lambda x: np.where(x < t_hit, 1.0 - x / t_hit, 0.0)  # noqa: E731
        exp_h = 1
    elif mode == 1:
        # Smooth quadratic/cubic landing onto y = 0 floor
        p = float(rng.uniform(2.0, 3.5))
        fn = lambda x: np.where(x < t_hit, np.maximum(1.0 - x / t_hit, 0.0) ** p, 0.0)  # noqa: E731
        exp_h = 0
    else:
        # Flat zero delay then smooth rise (lag phase!)
        p = float(rng.uniform(1.5, 3.0))
        fn = lambda x: np.where(  # noqa: E731
            x > t_hit, np.maximum((x - t_hit) / (1.0 - t_hit), 0.0) ** p, 0.0
        )
        exp_h = 1 if p < 1.8 else 0

    n_vis = int(rng.integers(4, 9))
    n_pre = max(1, int(round((n_vis - 1) * t_hit)))
    n_post = max(2, n_vis - 1 - n_pre)
    pre = np.linspace(0.0, t_hit, n_pre + 1)[:-1]
    post = np.linspace(t_hit, 1.0, n_post + 1)
    tau_vis = np.unique(np.concatenate((pre, post)))
    y_vis, y_grid, _ = _normalize_track(fn(tau_vis), fn(grid), np.zeros(0))
    return ArenaTrack(
        name=f"floor_{idx}",
        regime="zero_floor",
        tau=tau_vis,
        yn=y_vis,
        origin_anchored=bool(y_vis[0] == 0.0),
        grid=grid,
        y_true=y_grid,
        hidden_tau=np.zeros(0),
        hidden_y=np.zeros(0),
        expected_hinges=exp_h,
        expected_inflections=0,
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
        kink_tau=t_hit if exp_h == 1 else None,
    )


def _gen_c0_switch(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    t_sw = float(rng.uniform(0.22, 0.72))
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Remifentanil-style infusion rise to plateau -> sudden exponential washout!
        k1 = float(rng.uniform(3.0, 9.0))
        k2 = float(rng.uniform(4.0, 11.0))
        y_sw = 1.0 - np.exp(-k1 * t_sw)
        fn = lambda x: np.where(  # noqa: E731
            x <= t_sw,
            1.0 - np.exp(-k1 * x),
            y_sw * np.exp(-k2 * (x - t_sw)),
        )
        orig = True
    elif mode == 1:
        # Tent / ramp up then sharp decay
        k2 = float(rng.uniform(2.5, 8.0))
        fn = lambda x: np.where(  # noqa: E731
            x <= t_sw,
            x / t_sw,
            np.exp(-k2 * (x - t_sw)),
        )
        orig = True
    else:
        # Exponential decay then sudden secondary bolus / ramp up
        k1 = float(rng.uniform(2.5, 6.0))
        y_sw = float(np.exp(-k1 * t_sw))
        slope2 = float(rng.uniform(0.8, 2.0))
        fn = lambda x: np.where(  # noqa: E731
            x <= t_sw,
            np.exp(-k1 * x),
            y_sw + slope2 * (x - t_sw),
        )
        orig = False

    n_pre = int(rng.integers(3, 7))
    n_post = int(rng.integers(4, 8))
    pre = np.linspace(0.0, t_sw, n_pre + 1)[:-1]
    if rng.random() < 0.5:
        u_post = np.linspace(0.0, 1.0, n_post + 1) ** float(rng.uniform(1.8, 3.0))
        post = t_sw + (1.0 - t_sw) * u_post
    else:
        post = np.linspace(t_sw, 1.0, n_post + 1)
    tau_vis = np.unique(np.concatenate((pre, post)))
    y_vis, y_grid, _ = _normalize_track(fn(tau_vis), fn(grid), np.zeros(0))
    return ArenaTrack(
        name=f"switch_{idx}",
        regime="c0_switch",
        tau=tau_vis,
        yn=y_vis,
        origin_anchored=orig,
        grid=grid,
        y_true=y_grid,
        hidden_tau=np.zeros(0),
        hidden_y=np.zeros(0),
        expected_hinges=1,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
        kink_tau=t_sw,
    )


def _gen_wave(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    cycles = float(rng.uniform(1.0, 2.2))
    damp = float(rng.uniform(0.5, 2.5))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    base = float(rng.uniform(0.35, 0.65))
    amp = float(rng.uniform(0.25, 0.45))

    def raw(x: np.ndarray) -> np.ndarray:
        return base + amp * np.exp(-damp * x) * np.cos(2.0 * np.pi * cycles * x + phase)

    floor_shift = max(0.0, -float(np.min(raw(grid))) + 0.02)
    fn = lambda x: raw(x) + floor_shift  # noqa: E731

    n_all = int(rng.integers(10, 17))
    tau_all = _sample_irregular_tau(rng, n_all)
    y_all = fn(tau_all)
    y_grid = fn(grid)

    hid_idx = np.sort(rng.choice(np.arange(2, n_all - 2), size=2, replace=False))
    vis_mask = np.ones(n_all, dtype=bool)
    vis_mask[hid_idx] = False
    y_vis, y_grid, y_hid = _normalize_track(y_all[vis_mask], y_grid, y_all[hid_idx])
    return ArenaTrack(
        name=f"wave_{idx}",
        regime="wave",
        tau=tau_all[vis_mask],
        yn=y_vis,
        origin_anchored=False,
        grid=grid,
        y_true=y_grid,
        hidden_tau=tau_all[hid_idx],
        hidden_y=y_hid,
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
    )


def _gen_noisy(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Noisy straight line (rising, flat, or falling)
        y0 = float(rng.uniform(0.15, 0.85))
        y1 = float(rng.uniform(0.15, 0.85))
        fn = lambda x: y0 + (y1 - y0) * x  # noqa: E731
    elif mode == 1:
        # Noisy gentle exponential
        k = float(rng.uniform(1.5, 4.0))
        fn = lambda x: 0.15 + 0.85 * np.exp(-k * x)  # noqa: E731
    else:
        # Noisy sigmoid / logistic rise
        k = float(rng.uniform(5.0, 10.0))
        x0 = float(rng.uniform(0.35, 0.65))
        fn = lambda x: 0.12 + 0.82 / (1.0 + np.exp(-k * (x - x0)))  # noqa: E731

    n_vis = int(rng.integers(10, 18))
    tau_vis = _sample_irregular_tau(rng, n_vis)
    y_clean_vis = fn(tau_vis)
    y_grid = fn(grid)
    sigma = float(rng.uniform(0.025, 0.055))
    noise = rng.normal(0.0, sigma, size=n_vis)
    y_noisy = np.maximum(y_clean_vis + noise, 0.01)

    y_vis, y_grid, _ = _normalize_track(y_noisy, y_grid, np.zeros(0))
    return ArenaTrack(
        name=f"noisy_{idx}",
        regime="noisy",
        tau=tau_vis,
        yn=y_vis,
        origin_anchored=False,
        grid=grid,
        y_true=y_grid,
        hidden_tau=np.zeros(0),
        hidden_y=np.zeros(0),
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=True,
        zero_mask=y_grid < 1e-6,
    )


def _gen_log_spaced_pk(rng: np.random.Generator, idx: int) -> ArenaTrack:
    grid = EVAL_GRID
    ke = float(rng.uniform(2.0, 6.0))
    ka = ke * float(rng.uniform(6.0, 18.0))
    fn = lambda x: np.maximum(np.exp(-ke * x) - np.exp(-ka * x), 0.0)  # noqa: E731
    n_all = int(rng.integers(8, 13))
    tau_all = _sample_irregular_tau(rng, n_all, log_skew=True)
    y_all = fn(tau_all)
    y_grid = fn(grid)

    hid_idx = np.array([2], dtype=np.int64) if n_all >= 7 else np.zeros(0, dtype=np.int64)
    vis_mask = np.ones(n_all, dtype=bool)
    if hid_idx.size:
        vis_mask[hid_idx] = False
    y_vis, y_grid, y_hid = _normalize_track(
        y_all[vis_mask], y_grid, y_all[hid_idx] if hid_idx.size else np.zeros(0)
    )
    return ArenaTrack(
        name=f"logpk_{idx}",
        regime="log_pk",
        tau=tau_all[vis_mask],
        yn=y_vis,
        origin_anchored=True,
        grid=grid,
        y_true=y_grid,
        hidden_tau=tau_all[hid_idx],
        hidden_y=y_hid,
        expected_hinges=0,
        expected_inflections=_count_true_inflections(grid, y_grid),
        is_noisy=False,
        zero_mask=y_grid < 1e-6,
    )


_GENERATORS = (
    _gen_random_smooth,
    _gen_boundary_curvature,
    _gen_unseen_peak,
    _gen_zero_floor,
    _gen_c0_switch,
    _gen_wave,
    _gen_noisy,
    _gen_log_spaced_pk,
)


def sample_arena_batch(
    rng: np.random.Generator,
    n_tracks: int = 24,
) -> list[ArenaTrack]:
    """Sample a balanced batch of procedural survival tracks across all 8 physical regimes."""
    tracks: list[ArenaTrack] = []
    for i in range(n_tracks):
        gen = _GENERATORS[i % len(_GENERATORS)]
        tracks.append(gen(rng, i))
    return tracks
