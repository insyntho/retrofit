"""End to end on exact dots: the compressor finds the generating tree (or one of equal cost
that rides identically) and never more numbers than the truth."""

import numpy as np

from argon.compress import compress, cut_times, segmentations
from argon.judge import make_judge
from argon.letters import read
from argon.series import from_arrays


def _run(t, y):
    s = from_arrays(t, y, "test")
    judge = make_judge(s.tau, s.v)
    return judge, compress(judge, read(judge.trace), max_seconds=60)


def test_exponential_is_one_piece():
    t = np.linspace(0, 10, 12)
    judge, c = _run(t, 3 * np.exp(-0.4 * t) + 0.5)
    assert c.answer is not None and str(c.answer) == "exp∘ε" and c.cost == 3
    assert c.answer.verdict.gap < 1e-3


def test_corner_is_a_junction_letter():
    """Two lines glued at an angle read one bent letter; the cut must go through it."""
    t = np.linspace(0, 10, 14)
    judge, c = _run(t, np.where(t < 5, 0.2 * t, 1 + 1.5 * (t - 5)))
    assert judge.word == "A"
    assert c.answer is not None and str(c.answer) == "ε ⧺ ε" and c.cost == 4
    knot = c.answer.fit.model.split(c.answer.fit.params)[2][0]
    assert abs(knot - 0.5) < 0.02


def test_cuts_between_and_through_letters():
    t = np.linspace(0, 10, 14)
    s = from_arrays(t, np.where(t < 5, 0.2 * t, 1 + 1.5 * (t - 5)), "test")
    judge = make_judge(s.tau, s.v)
    reading = read(judge.trace)
    cuts = cut_times(reading, judge.rail)
    assert len(cuts) == 2 * len(reading.runs) + 1
    corners = zip(cuts[1::2], reading.runs, strict=True)
    assert all((c is None) == (r.letter == "ε") for c, r in corners)
    segs = list(segmentations(cuts, 2))
    assert all(seg[0][0] == 0 and seg[-1][1] == len(cuts) - 1 for seg in segs)
