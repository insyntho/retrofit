"""Stage I / step 1: preprocess. Dots -> C2 rail -> causal T2L ride -> trace on N_SAMPLES arc-length samples.

Nothing here is learned. The rail is the natural cubic through the dots; the ride is the trolley + steel cable +
load physics. Everything after this step reads the trace (or what was read off it), never the dots.
"""

from __future__ import annotations

import numpy as np

from krypton.stage1.preprocess.rail import Rail, build_rail
from krypton.stage1.preprocess.t2l import Trace, ride

N_SAMPLES = 1024  # samples per string (Edy's number)


def with_origin(t, y) -> tuple[np.ndarray, np.ndarray]:
    """Edy's origin rule: put a dot at (0, 0) unless the data already has a dot at t = 0.

    Without it the rail starts at the first measured dot and Stage II extrapolates back towards t = 0 freely.
    Only added when every time is > 0 (a dot at t <= 0 means the data already covers the start).
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) and float(t.min()) > 0.0:
        return np.concatenate([[0.0], t]), np.concatenate([[0.0], y])
    return t, y


def preprocess(t, y, *, n: int = N_SAMPLES, origin: bool = True) -> tuple[Rail, Trace]:
    """origin=True applies with_origin first, so the rail, the runes and Stage II all see the (0, 0) dot."""
    if origin:
        t, y = with_origin(t, y)
    rail = build_rail(np.asarray(t, float), np.asarray(y, float), n=n)
    return rail, ride(rail)


__all__ = ["N_SAMPLES", "with_origin", "Rail", "Trace", "build_rail", "preprocess", "ride"]
