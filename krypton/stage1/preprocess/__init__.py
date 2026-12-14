"""Stage I / step 1: preprocess. Dots -> C2 rail -> causal T2L ride -> trace on N_SAMPLES arc-length samples.

Nothing here is learned. The rail is the cubic through the dots (not-a-knot ends); the ride is the trolley + steel cable +
load physics. Everything after this step reads the trace (or what was read off it), never the dots.
"""

from __future__ import annotations

import numpy as np

from krypton.stage1.preprocess.rail import Rail, build_rail
from krypton.stage1.preprocess.t2l import Trace, ride

N_SAMPLES = 1024  # samples per string (Edy's number)


def with_origin(t, y, start: str = "zero") -> tuple[np.ndarray, np.ndarray]:
    """Edy's origin rule: every curve starts at t = 0. If the data has no dot at t <= 0, add one at t = 0:
      start="zero"  (0, 0)           the usual case (things start at 0)
      start="flat"  (0, first y)     the curve was already there: flat from the axis to the first dot
      start="none"  add nothing
    The dots alone can't tell "zero" from "flat" (both pass through every dot), so it's a setting, default zero.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if start == "none" or not len(t) or float(t.min()) <= 0.0:
        return t, y
    if start not in ("zero", "flat"):
        raise ValueError(f"start must be zero, flat or none, got {start!r}")
    y0 = 0.0 if start == "zero" else float(y[np.argmin(t)])
    return np.concatenate([[0.0], t]), np.concatenate([[y0], y])


def preprocess(t, y, *, n: int = N_SAMPLES, start: str = "zero") -> tuple[Rail, Trace]:
    """Applies with_origin first, so the rail, the runes and Stage II all see the t = 0 dot."""
    t, y = with_origin(t, y, start)
    rail = build_rail(np.asarray(t, float), np.asarray(y, float), n=n)
    return rail, ride(rail)


__all__ = ["N_SAMPLES", "with_origin", "Rail", "Trace", "build_rail", "preprocess", "ride"]
