"""Read the letters on the T2L trace.

The T2L only measures. Two facts of its physics give the letters back exactly:

1. The bending moment channel is the curvature kappa(s), so sign(y'') = sign(moment).
2. The heading obeys d(theta)/ds = kappa, so theta(s) = theta0 + integral of the moment
   (the moment is the cell-averaged curvature, so this sum is exact at every cell edge).
   The one unknown, theta0, is fixed by the motor channel: the motor balances gravity and the
   cable pull along the tangent, F = sin(theta) - (1 + tension) sin(phi - theta), with phi the
   sway angle. theta0 is the single constant that makes this balance hold along the whole ride.
   sign(y') = sign(theta).

A run is a maximal stretch where both signs are constant. A run that turns the heading by
less than MIN_TURN is too gentle to call a bend: it reads as ε (straight). The word is the
sequence of letters of the bent runs; where dropping a gentle run leaves two letters that are
not neighbours on the square, the square forces the missing ones back (word.repair).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .rail import cell_edges
from .t2l import Trace
from .word import LETTER_OF, repair

MIN_TURN = np.pi / 8


@dataclass(frozen=True)
class Run:
    letter: str  # "A".."D", or "ε" when the run turns less than MIN_TURN
    s0: float
    s1: float
    turning: float


@dataclass(frozen=True)
class Reading:
    heading: np.ndarray
    runs: tuple[Run, ...]
    word: str  # the literal word: letters of the bent runs, repaired on the square

    def bent_runs(self) -> list[Run]:
        return [r for r in self.runs if r.letter != "ε"]


def heading(trace: Trace) -> np.ndarray:
    """theta(s) recovered from the moment and motor channels."""
    edges = cell_edges(trace.s)
    at_edges = np.concatenate([[0.0], np.cumsum(trace.moment * np.diff(edges))])
    turned = at_edges[:-1] + trace.moment * (trace.s - edges[:-1])
    phi = np.radians(trace.sway)
    pull = 1.0 + trace.tension

    def imbalance(theta0):
        th = theta0 + turned
        return np.mean((trace.motor - (np.sin(th) - pull * np.sin(phi - th))) ** 2)

    lo, hi = -np.pi / 2 - turned.min(), np.pi / 2 - turned.max()
    grid = np.linspace(lo, hi, 721)
    k = int(np.argmin([imbalance(x) for x in grid]))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    theta0 = minimize_scalar(imbalance, bounds=(a, b), method="bounded", options={"xatol": 1e-12}).x
    return theta0 + turned


def read(trace: Trace, min_turn: float = MIN_TURN) -> Reading:
    th = heading(trace)
    k = trace.moment
    s1 = np.where(th >= 0, 1, -1)
    s2 = np.where(k >= 0, 1, -1)
    change = np.flatnonzero((s1[1:] != s1[:-1]) | (s2[1:] != s2[:-1])) + 1
    edges = np.concatenate([[0], change, [len(k)]])
    runs = []
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        seg = slice(a, min(b + 1, len(k)))
        turning = float(np.trapezoid(np.abs(k[seg]), trace.s[seg]))
        letter = LETTER_OF[(int(s1[a]), int(s2[a]))] if turning >= min_turn else "ε"
        runs.append(Run(letter, float(trace.s[a]), float(trace.s[min(b, len(k) - 1)]), turning))
    runs = _merge_straight(runs)
    word = repair(r.letter for r in runs if r.letter != "ε")
    return Reading(th, tuple(runs), word)


def _merge_straight(runs: list[Run]) -> list[Run]:
    out: list[Run] = []
    for r in runs:
        if out and out[-1].letter == r.letter:
            p = out[-1]
            out[-1] = Run(p.letter, p.s0, r.s1, p.turning + r.turning)
        else:
            out.append(r)
    return out
