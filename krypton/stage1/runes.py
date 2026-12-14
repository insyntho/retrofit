"""Runes: the only thing Level 1 hands to Level 2.

A rune is a stretch of the T2L moment trace (M = the taut string's baseline) with
  letter  A B C D  read from (slope sign, bend sign) of the trace on that stretch,
          A = (+,+), B = (+,-), C = (-,-), D = (-,+)   [same rule as the old word.py]
          ε = a boring stretch (flat / not worth a letter)
  charge  '+'    whole stretch above M
          '-'    whole stretch below M
          '+1/2' crosses M, HEAD (start) above
          '-1/2' crosses M, HEAD (start) below
          ''     for ε
and it keeps its own slice of the trace (moment, sway, tension, motor, t), so nothing is lost.

Exact vs learned (said up front, as asked):
  EXACT  letter and charge. They are sign tests on the trace, i.e. math, not a guess.
  EXACT  where a letter run starts/ends (the growing window stops the moment the signs change).
  LEARNED whether a letter run is "real" or a wiggle that should melt into ε (model/keeper.py).
  EXACT  ε-point vs ε-interval: a gap is an interval only if it is at least as long as the dot spacing
         where it sits (shorter than one measurement step = the runes touch = ε-point).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LETTERS = ("ε", "A", "B", "C", "D")
CHARGES = ("", "+", "-", "+1/2", "-1/2")
ZERO_REL = 1e-3  # |m| below this fraction of the string's peak counts as "on M" for the charge test


@dataclass
class Rune:
    letter: str
    charge: str
    i0: int  # first sample (inclusive)
    i1: int  # last sample (exclusive)
    t0: float  # normalized time at the head
    t1: float  # normalized time at the tail
    data: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    numbers: dict[str, float] = field(default_factory=dict)
    keep_prob: float = 1.0
    eps_point_before: bool = False  # touches the previous rune (ε-point between them)

    @property
    def name(self) -> str:
        return self.letter if self.letter == "ε" else f"{self.letter}{self.charge}"

    def __len__(self) -> int:
        return self.i1 - self.i0


def letter_signs(m: np.ndarray, s: np.ndarray, t: np.ndarray, t_dots: np.ndarray) -> np.ndarray:
    """Per-sample letter index 1..4 (A..D) from the signs of slope and bend of the moment trace. Exact.

    The bend is measured as the change of slope across ONE LOCAL DOT SPACING, not sample to sample. Reason: on a
    natural cubic rail y'' is a straight line inside each gap and y''' jumps at each dot, so M is a chain of nearly
    straight pieces with a corner at each dot. Sample to sample, the small leftover bend inside a gap can point
    the other way from the corner, so the bend sign can flip inside a gap and back at the dot (logistic on 12
    dots: 19 flips on the rail, 14 of them at dots, vs 11 on the true curve). Across one dot spacing, corner and
    gap count together = the net bend the dots support. With dense dots the spacing is one sample and this is
    the plain second difference.
    """
    n = len(m)
    d1 = np.gradient(m, s)
    k = np.clip(np.searchsorted(t_dots, t), 1, len(t_dots) - 1)
    dt_per_sample = np.maximum(np.gradient(t), 1e-12)
    half = np.maximum(1, np.round(0.5 * (t_dots[k] - t_dots[k - 1]) / dt_per_sample)).astype(np.int64)
    idx = np.arange(n)
    d2 = d1[np.clip(idx + half, 0, n - 1)] - d1[np.clip(idx - half, 0, n - 1)]
    up = d1 >= 0
    convex = d2 >= 0
    out = np.empty(len(m), dtype=np.int64)
    out[up & convex] = 1  # A
    out[up & ~convex] = 2  # B
    out[~up & ~convex] = 3  # C
    out[~up & convex] = 4  # D
    return out


def charge_of(m_slice: np.ndarray, scale: float) -> str:
    """Charge by the HEAD: '+', '-', '+1/2' (crosses M, starts above), '-1/2' (crosses M, starts below)."""
    z = ZERO_REL * scale
    pos = bool(np.any(m_slice > z))
    neg = bool(np.any(m_slice < -z))
    if pos and neg:
        head = m_slice[np.argmax(np.abs(m_slice) > z)]  # first sample that is clearly off M
        return "+1/2" if head > 0 else "-1/2"
    if pos:
        return "+"
    if neg:
        return "-"
    return "+"  # sits on M: no side, treat as + (only happens for ~zero slices, which the keeper drops)
