"""Stage I / step 1: preprocess. Dots -> C2 rail -> causal T2L ride -> trace on N_SAMPLES arc-length samples.

Nothing here is learned. The rail is the natural cubic through the dots; the ride is the trolley + steel cable +
load physics. Everything after this step reads the trace (or what was read off it), never the dots.
"""

from __future__ import annotations

import numpy as np

from krypton.stage1.preprocess.rail import Rail, build_rail
from krypton.stage1.preprocess.t2l import Trace, ride

N_SAMPLES = 1024  # samples per string (Edy's number)


def preprocess(t, y, *, n: int = N_SAMPLES) -> tuple[Rail, Trace]:
    rail = build_rail(np.asarray(t, float), np.asarray(y, float), n=n)
    return rail, ride(rail)


__all__ = ["N_SAMPLES", "Rail", "Trace", "build_rail", "preprocess", "ride"]
