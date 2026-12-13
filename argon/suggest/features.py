"""What the suggester sees of a span: the T2L trace of the span's own rail, nothing else.

The span's dots get their own rail in their own frame (time range -> width FRAME_W, value
range -> height 1), the T2L rides it, and the four channels are resampled on GRID points of
arc length, each divided by its peak. Three numbers ride along: the dot count, the literal
word's length and the trace's arc length. The same function makes training examples and
reads spans at run time, so the two can never drift apart.
"""

from __future__ import annotations

import numpy as np

from ..letters import read
from ..rail import build_rail
from ..t2l import ride

GRID = 256
N_SCALARS = 3


def features(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(trace (4, GRID) float32, scalars (N_SCALARS,) float32), or None if the dots are flat."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 4 or np.ptp(y) <= 1e-12 or not np.all(np.isfinite(y)):
        return None
    tr = ride(build_rail(t, y))
    x = tr.on_grid(GRID)
    x = x / np.abs(x).max(1, keepdims=True).clip(1e-9)
    word = read(tr).word
    scalars = np.array([len(t) / 32.0, len(word) / 16.0, tr.s[-1] / 8.0])
    return x.astype(np.float32), scalars.astype(np.float32)
