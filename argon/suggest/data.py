"""Synthetic training examples: a library piece with random numbers, seen through random dots.

Numbers are drawn per node role exactly as the fitter draws its starts (fit.draw), over a
random number of loops; dots are n random times in [0, 1] (both ends included), n between
MIN_DOTS and MAX_DOTS. The label is the piece's index in the library. Curves that overflow,
are flat, or that the dots cannot see (fewer dots than the piece has numbers) are redrawn.
"""

from __future__ import annotations

import numpy as np

from ..fit import Hints, draw
from ..grammar.library import library
from .features import features

MIN_DOTS = 6
MAX_DOTS = 32


def example(rng: np.random.Generator, index: int, tries: int = 50):
    """(trace, scalars) for library piece `index`, or None if no draw worked."""
    piece = library()[index]
    for _ in range(tries):
        n = int(rng.integers(max(MIN_DOTS, piece.cost + 1), MAX_DOTS + 1))
        if rng.random() < 0.3:
            t = np.linspace(0.0, 1.0, n)
        else:
            t = np.sort(np.r_[0.0, 1.0, rng.uniform(0.0, 1.0, n - 2)])
            if np.any(np.diff(t) < 1e-3):
                continue
        hints = Hints(float(np.exp(rng.uniform(np.log(0.25), np.log(4.0)))), 0.0, 1.0)
        p = np.array(draw(piece.tree, rng, hints), float)
        with np.errstate(all="ignore"):
            y, _ = piece.tree.evaluate(t, p)
            dense, _ = piece.tree.evaluate(np.linspace(0, 1, 401), p)
        if not (np.all(np.isfinite(dense)) and np.abs(dense).max() < 1e6):
            continue
        f = features(t, y)
        if f is not None:
            return f
    return None


def shard(seed: int, count: int):
    """count examples, labels uniform over the library. Returns (X, S, labels)."""
    rng = np.random.default_rng(seed)
    m = len(library())
    xs, ss, ls = [], [], []
    while len(ls) < count:
        i = int(rng.integers(m))
        f = example(rng, i)
        if f is not None:
            xs.append(f[0])
            ss.append(f[1])
            ls.append(i)
    return np.stack(xs).astype(np.float16), np.stack(ss), np.array(ls, np.int16)
