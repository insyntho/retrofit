"""Runes: the only thing Level 1 hands to Level 2.

A rune is a stretch of the T2L moment trace (M = the taut string's baseline) with
  letter  A B C D  read from (trace slope sign, trolley heading sign) on that stretch,
          A = (up,up), B = (up,down), C = (down,down), D = (down,up)   [see letter_signs]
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


def letter_signs(m: np.ndarray, s: np.ndarray, t: np.ndarray, t_dots: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Per-sample letter index 1..4 (A..D). Exact.

    Two bits, both ones the dots actually support (gallery/mathmaxx, 2026-12-14):
      bit 1: is the moment trace going up or down (slope sign of M, ~ 3rd derivative of the curve).
      bit 2: is the trolley heading up or down (sign of the rail heading angle, ~ 1st derivative).
    The old bit 2 was the BEND of the trace (~ 4th derivative). Inside each gap a cubic rail has a zero 4th
    derivative, so that bit was set by spline leftovers: right .48 of the time on 5 dots, .62 on 8.
    Heading is right .94 / .98.
      A = (trace up,   heading up)     B = (trace up,   heading down)
      C = (trace down, heading down)   D = (trace down, heading up)
    t and t_dots stay in the signature for callers; the letter no longer needs the dot spacing.
    """
    up = np.gradient(m, s) >= 0
    head_up = np.asarray(theta) >= 0
    out = np.empty(len(m), dtype=np.int64)
    out[up & head_up] = 1  # A
    out[up & ~head_up] = 2  # B
    out[~up & ~head_up] = 3  # C
    out[~up & head_up] = 4  # D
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
