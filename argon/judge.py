"""The T2L judge: does a candidate ride like the data?

The data never reaches the judge as residuals. The judge only compares T2L traces and words.

Observation model. If the candidate were the truth, the rail we would have built is the rail
through the candidate's values at the dot times. So the judge rebuilds exactly that rail and
rides it. Its trace gap against the data's own ride is the candidate's disagreement with the
data, seen through the T2L. The true curve scores 0 by construction (the dots are exact), so
the judge never rejects the truth. (Comparing the candidate's own dense ride to the data rail
instead would reject the truth whenever the dots are sparse: on the repressilator at 20 dots
the true curve's dense ride is 0.26-0.62 away from the rail's ride.)

Floor. How far is "the same ride"? Leave one dot out, rebuild the rail, ride it: the trace
change L_k is what dot k tells the ride. Two rules, both needed:

  whole box   the gap is at most the RMS of the L_k over the interior dots (the floor);
  every dot   moving only dot k to the candidate's value changes the ride by at most L_k:
              the candidate may not say less about any dot than leaving that dot out would.

The whole-box rule alone is an average, and on sparse data one dot (the peak) dominates it:
on Theoph subject 1 a tree that missed the second dot by 20% of the range passed it. The
per-dot rule closes that. The end dots cannot be left out (they fix the box), so they borrow
the L of their neighbour. The truth still scores 0 on both rules.

Word. Between dots a fitted tree can do anything (8 numbers on 12 dots can thread the dots and
swing wildly in between). The candidate's own dense curve is read with the same reader and its
word must agree with the literal word (`words_agree`): identical, except that each end may
gain or lose one letter. The ends get that slack because the rail is weakest there (natural
end conditions force zero curvature at both ends, so an end lobe can vanish or shrink). An
excursion between two dots cannot hide in that slack: going out and coming back takes two
extra extrema, so at least two extra letters inside the word.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .letters import read
from .rail import Rail, build_rail
from .t2l import GRID, Trace, ride

DENSE = np.linspace(0.0, 1.0, 801)


def trace_gap(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float:
    """RMS difference of two (4, GRID) traces, each channel in units of the data's peak."""
    return float(np.sqrt(np.mean(((a - b) / scale) ** 2)))


@dataclass
class Judge:
    tau: np.ndarray  # dot times in the box
    v: np.ndarray  # dot values in the box
    rail: Rail
    trace: Trace
    word: str
    floor: float
    loo: np.ndarray  # L_k for every dot (the ends borrow their neighbour's)

    @property
    def grid(self) -> np.ndarray:
        return self.trace.on_grid(GRID)

    @property
    def scale(self) -> np.ndarray:
        return np.abs(self.grid).max(1, keepdims=True).clip(1e-9)

    def ride_of_values(self, values: np.ndarray) -> np.ndarray | None:
        if not np.all(np.isfinite(values)):
            return None
        r = build_rail(self.tau, values, y_span=1.0)
        return ride(r).on_grid(GRID)

    def worst_dot(self, values: np.ndarray, only: np.ndarray) -> float:
        """Largest ratio (ride change when only dot k takes its candidate value) / L_k."""
        worst = 0.0
        for k in np.flatnonzero(only):
            if values[k] == self.v[k]:
                continue
            moved = self.v.copy()
            moved[k] = values[k]
            g = self.ride_of_values(moved)
            ratio = np.inf if g is None else trace_gap(g, self.grid, self.scale) / self.loo[k]
            worst = max(worst, ratio)
            if worst > 1.0:
                break
        return worst

    def gap(self, curve, lo: float = 0.0, hi: float = 1.0) -> float:
        """Observation-model gap: the rail through the curve's values at the dot times.

        With a window [lo, hi], only the dots inside it take the curve's values; the others keep
        the data's. That judges one piece of a concatenation on its own span."""
        values = self.v.copy()
        inside = (self.tau >= lo) & (self.tau <= hi)
        values[inside] = np.asarray(curve(self.tau[inside]), float)
        g = self.ride_of_values(values)
        return np.inf if g is None else trace_gap(g, self.grid, self.scale)

    def dense_word(self, curve, lo: float = 0.0, hi: float = 1.0) -> str | None:
        """The word of the curve itself on [lo, hi], read in the box's frame."""
        t = np.linspace(lo, hi, max(int(round((hi - lo) * (DENSE.size - 1))) + 1, 41))
        y = np.asarray(curve(t), float)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
            return None
        return read(ride(build_rail(t, y, y_span=1.0, t_span=1.0))).word

    def verdict(self, curve, lo: float = 0.0, hi: float = 1.0, word: str | None = None) -> Verdict:
        """Whole-box gap within the floor, every dot within its own L_k, then the curve's own
        word must agree with the literal word (of the window, when one is given)."""
        g = self.gap(curve, lo, hi)
        if not g <= self.floor:
            return Verdict(g, None, False)
        inside = (self.tau >= lo) & (self.tau <= hi)
        values = self.v.copy()
        values[inside] = np.asarray(curve(self.tau[inside]), float)
        if self.worst_dot(values, inside) > 1.0:
            return Verdict(g, None, False)
        w = self.dense_word(curve, lo, hi)
        target = self.word if word is None else word
        return Verdict(g, w, w is not None and words_agree(w, target))


def words_agree(a: str, b: str) -> bool:
    """Equal after dropping at most one letter at each end of each word (keeping a common core;
    an empty core only when neither word has more than one letter)."""
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                for m in (0, 1):
                    ca, cb = a[i : len(a) - j], b[k : len(b) - m]
                    if ca == cb and (ca or max(len(a), len(b)) <= 1):
                        return True
    return False


@dataclass(frozen=True)
class Verdict:
    gap: float
    word: str | None  # the candidate's own dense word; None when a gap rule already failed
    accepted: bool


def make_judge(tau: np.ndarray, v: np.ndarray) -> Judge:
    rail = build_rail(tau, v, y_span=1.0)
    tr = ride(rail)
    word = read(tr).word
    grid = tr.on_grid(GRID)
    scale = np.abs(grid).max(1, keepdims=True).clip(1e-9)
    loo = []
    for k in range(1, len(tau) - 1):
        keep = np.arange(len(tau)) != k
        rk = build_rail(tau[keep], v[keep], y_span=1.0)
        loo.append(trace_gap(ride(rk).on_grid(GRID), grid, scale))
    floor = float(np.sqrt(np.mean(np.square(loo)))) if loo else 0.0
    per_dot = np.array([loo[0], *loo, loo[-1]]) if loo else np.zeros(len(tau))
    return Judge(tau, v, rail, tr, word, floor, np.maximum(per_dot, 1e-12))
