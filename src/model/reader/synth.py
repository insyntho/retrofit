"""Synthetic curves from the grammar -> sparse dots -> rail -> T2L trace, labelled with the tree."""

from __future__ import annotations

import numpy as np

from lib.grammar import TEMPLATES, letters, sample_coefs
from lib.rail import build_rail, frame_kappa
from lib.t2l import ride

GRID = 256
RAIL_N = 1024
DENSE = np.linspace(0.0, 1.0, 4001)
MAX_RAIL_MISS = 0.08


def design(rng, n):
    kind = rng.integers(3)
    if kind == 0:
        t = np.linspace(0, 1, n) + rng.uniform(-0.35, 0.35, n) / max(n - 1, 1)
    elif kind == 1:
        t = np.geomspace(1, 1 + rng.uniform(5, 60), n) - 1
    else:
        t = np.sort(rng.uniform(0, 1, n))
    t = np.sort(np.clip(t, 0, None))
    t = (t - t[0]) / max(t[-1] - t[0], 1e-12)
    if np.min(np.diff(t)) < 0.15 / n:
        return design(rng, n)
    return t


def draw_curve(rng, k=None):
    k = rng.integers(len(TEMPLATES)) if k is None else k
    T = TEMPLATES[k]
    for _ in range(50):
        q = T.sample_q(rng)
        with np.errstate(all="ignore"):
            cols = T.columns(DENSE, q)
        span = np.ptp(cols, 0)
        if not np.all(np.isfinite(cols)) or np.any(span[1:] < 1e-9):
            continue
        c = sample_coefs(T, rng) / np.where(span > 0, span, 1)
        y = cols @ c
        if np.ptp(y) > 1e-6 * np.abs(cols @ np.abs(c)).max() and np.isfinite(y).all():
            return k, q, c, y
    return None


def sample(rng, n_lo=5, n_hi=30):
    k = int(rng.integers(len(TEMPLATES)))
    while True:
        got = draw_curve(rng, k)
        if got is None:
            continue
        k, q, c, ydense = got
        n = int(rng.integers(n_lo, n_hi + 1))
        td = design(rng, n)
        yd = np.interp(td, DENSE, ydense)
        lo, span = yd.min(), np.ptp(yd)
        if span < 1e-9 * max(1.0, np.abs(yd).max()):
            continue
        rail = build_rail(td, (yd - lo) / span, n=RAIL_N)
        ytrue = (ydense - lo) / span
        if np.abs(rail.spline(DENSE) - ytrue).max() > MAX_RAIL_MISS:
            continue
        return k, rail, ytrue


def true_letters(rail, ytrue, grid_s, t=DENSE):
    d1 = np.gradient(ytrue, t)
    d2 = np.gradient(d1, t)
    tt = np.interp(grid_s, rail.s, rail.t_of_s)
    dy = np.interp(tt, t, d1)
    kap = frame_kappa(tt, None, dy, np.interp(tt, t, d2), 1.0, 1.0)
    return letters(dy, kap, grid_s)


def resample(tr, grid_s):
    return np.stack([np.interp(grid_s, tr.s, c) for c in tr.stack()])


def make_batch(seed: int, n: int):
    rng = np.random.default_rng(seed)
    items = [sample(rng) for _ in range(n)]
    S = np.stack([r.s for _, r, _ in items])
    th = np.stack([r.theta for _, r, _ in items])
    ka = np.stack([r.kappa for _, r, _ in items])
    tr = ride(S, th, ka)
    X = np.empty((n, 4, GRID), np.float32)
    L = np.empty((n, GRID), np.int8)
    for i, (_k, rail, ytrue) in enumerate(items):
        g = np.linspace(0, rail.length, GRID)
        X[i] = np.stack(
            [np.interp(g, S[i], c[i]) for c in (tr.moment, tr.sway, tr.tension, tr.motor)]
        )
        L[i] = true_letters(rail, ytrue, g)
    return dict(
        X=X,
        y=np.array([k for k, _, _ in items], np.int16),
        L=L,
        S=np.array([r.length for _, r, _ in items], np.float32),
    )
