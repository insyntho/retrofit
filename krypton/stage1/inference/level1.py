"""Level 1: read the T2L trace left to right into a list of charged runes.

  1. growing window  start at the left edge. 1-2 samples = "idk" (the window just grows). From 3 samples on,
                     the window has a letter. Keep growing while the next sample has the same letter; the
                     moment it doesn't, cut, emit (letter, charge by HEAD, its slice of the trace), restart.
  2. keep or melt    the learned keeper says, per letter run, "real rune" or "wiggle". Wiggles melt into gaps.
  3. ε               every gap between kept runes becomes an ε-interval token (with its length).
                     Runes that touch get an ε-point flag instead (no token, they share a boundary).
  4. refine pass     only allowed to nudge boundaries and insert/remove ε:
                       a. an ε-interval shorter than the local dot spacing is too small to count -> ε-point,
                          and the boundary moves to the middle of the old gap
                       b. two touching runes with the same letter and charge are one rune a wiggle split -> merge
                       c. charges and numbers are re-measured on the final slices

Output: list[Rune]. Each rune carries its own slice of the trace and the numbers Level 2 is allowed to see.
"""

from __future__ import annotations

import numpy as np

from krypton.stage1.model.keeper import Keeper, rune_features, string_context
from krypton.stage1.preprocess import Rail, Trace
from krypton.stage1.runes import LETTERS, Rune, charge_of, letter_signs

IDK = 3  # samples before a window can name a letter (2nd difference needs 3 samples)
FLAT_STRING = 1e-9  # absolute curvature: a perfectly straight string has no runes at all


def growing_window(letters: np.ndarray) -> list[tuple[int, int, int]]:
    """Literal left-to-right growing window over per-sample letters. Returns [(i0, i1, letter_idx)]."""
    n = len(letters)
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and j - i < IDK:  # idk phase: just grow
            j += 1
        name = int(letters[j - 1])  # first moment the window can name itself
        while j < n and int(letters[j]) == name:
            j += 1
        out.append((i, j, name))
        i = j
    return out


def _spacing_at(t_dots: np.ndarray, tc: float) -> float:
    k = int(np.clip(np.searchsorted(t_dots, tc), 1, len(t_dots) - 1))
    return float(t_dots[k] - t_dots[k - 1])


class Level1:
    def __init__(self, keeper: Keeper | None = None, keep_threshold: float = 0.5):
        self.keeper = keeper
        self.keep_threshold = keep_threshold

    # ------------------------------------------------------------------ raw letter runs (exact)
    def raw_runs(self, rail: Rail, tr: Trace) -> tuple[list[Rune], np.ndarray, dict]:
        m, s, t = tr.moment, tr.s, tr.t_of_s
        ctx = string_context(m, s, tr.sway, tr.tension)
        letters = letter_signs(m, s, t, rail.t_dots, rail.theta)
        runs = []
        feats = []
        for i0, i1, li in growing_window(letters):
            r = self._make(LETTERS[li], i0, i1, tr, ctx)
            runs.append(r)
            feats.append(rune_features(m, s, t, tr.sway, tr.tension, i0, i1, r.letter, r.charge, rail.t_dots, ctx))
        return runs, np.asarray(feats, dtype=np.float32).reshape(len(runs), -1), ctx

    def _make(self, letter: str, i0: int, i1: int, tr: Trace, ctx: dict) -> Rune:
        sl = slice(i0, i1)
        charge = "" if letter == "ε" else charge_of(tr.moment[sl], ctx["scale"])
        data = {
            "t": tr.t_of_s[sl], "s": tr.s[sl], "moment": tr.moment[sl],
            "sway": tr.sway[sl], "tension": tr.tension[sl], "motor": tr.motor[sl],
        }
        return Rune(letter, charge, i0, i1, float(tr.t_of_s[i0]), float(tr.t_of_s[i1 - 1]), data)

    def _reslice(self, src: Rune, i0: int, i1: int, tr: Trace, ctx: dict, *, point: bool | None = None,
                 prob: float | None = None) -> Rune:
        r = self._make(src.letter, i0, i1, tr, ctx)
        r.keep_prob = src.keep_prob if prob is None else prob
        r.eps_point_before = src.eps_point_before if point is None else point
        return r

    # ------------------------------------------------------------------ full pass
    def __call__(self, rail: Rail, tr: Trace) -> list[Rune]:
        n = len(tr.moment)
        if float(np.abs(tr.moment).max()) < FLAT_STRING:
            return self._finish([self._make("ε", 0, n, tr, string_context(tr.moment, tr.s, tr.sway, tr.tension))],
                                rail, tr)
        runs, feats, ctx = self.raw_runs(rail, tr)
        probs = self.keeper.prob(feats) if self.keeper is not None else np.ones(len(runs))
        for r, p in zip(runs, probs, strict=True):
            r.keep_prob = float(p)
        kept = [r for r in runs if r.keep_prob >= self.keep_threshold]

        # ε for every gap (refine decides which gaps are too small to count)
        tokens: list[Rune] = []
        cursor = 0
        for r in kept:
            if r.i0 > cursor:
                tokens.append(self._make("ε", cursor, r.i0, tr, ctx))
            elif tokens:
                r.eps_point_before = True
            tokens.append(r)
            cursor = r.i1
        if cursor < n:
            tokens.append(self._make("ε", cursor, n, tr, ctx))
        tokens = self.refine(tokens, rail, tr, ctx)
        return self._finish(tokens, rail, tr, ctx)

    # ------------------------------------------------------------------ refine: nudge + insert/remove ε only
    def refine(self, tokens: list[Rune], rail: Rail, tr: Trace, ctx: dict) -> list[Rune]:
        if len(tokens) <= 1:
            return tokens
        # a. ε-intervals shorter than the dot spacing where they sit -> ε-point (boundary to the gap middle)
        out: list[Rune] = []
        k = 0
        while k < len(tokens):
            e = tokens[k]
            if e.letter == "ε" and (e.t1 - e.t0) < _spacing_at(rail.t_dots, 0.5 * (e.t0 + e.t1)):
                left = out[-1] if out and out[-1].letter != "ε" else None
                right = tokens[k + 1] if k + 1 < len(tokens) and tokens[k + 1].letter != "ε" else None
                if left is not None and right is not None:
                    mid = (e.i0 + e.i1) // 2
                    out[-1] = self._reslice(left, left.i0, mid, tr, ctx)
                    tokens[k + 1] = self._reslice(right, mid, right.i1, tr, ctx, point=True)
                    k += 1
                    continue
                if left is not None:  # trailing sliver: the last rune absorbs it
                    out[-1] = self._reslice(left, left.i0, e.i1, tr, ctx)
                    k += 1
                    continue
                if right is not None:  # leading sliver: the first rune absorbs it
                    tokens[k + 1] = self._reslice(right, e.i0, right.i1, tr, ctx)
                    k += 1
                    continue
            out.append(e)
            k += 1
        # b. touching runes with the same letter and charge = one rune split by a wiggle -> merge
        merged: list[Rune] = []
        for r in out:
            p = merged[-1] if merged else None
            if p is not None and r.eps_point_before and r.letter == p.letter != "ε" and r.charge == p.charge:
                merged[-1] = self._reslice(p, p.i0, r.i1, tr, ctx, prob=min(p.keep_prob, r.keep_prob))
            else:
                merged.append(r)
        return merged

    # ------------------------------------------------------------------ the numbers Level 2 may see
    def _finish(self, tokens: list[Rune], rail: Rail, tr: Trace, ctx: dict | None = None) -> list[Rune]:
        ctx = ctx or string_context(tr.moment, tr.s, tr.sway, tr.tension)
        for r in tokens:
            if r.letter != "ε":
                r.charge = charge_of(tr.moment[r.i0:r.i1], ctx["scale"])
            f = rune_features(tr.moment, tr.s, tr.t_of_s, tr.sway, tr.tension, r.i0, max(r.i1, r.i0 + 1),
                              r.letter, r.charge, rail.t_dots, ctx)
            r.numbers = {
                "log_len": float(f[0]), "log_dt": float(f[1]), "area": float(f[2]), "peak": float(f[3]),
                "mean": float(f[4]), "log_dots": float(f[5]), "log_spacing_ratio": float(f[6]),
                "swing": float(f[7]), "tension": float(f[8]), "sway": float(f[9]),
                "t0": r.t0, "t1": r.t1,
            }
        return tokens


def word(tokens: list[Rune]) -> str:
    """Human-readable word, '·' = ε-point between touching runes, 'ε' = ε-interval."""
    parts = []
    for r in tokens:
        if r.eps_point_before and parts:
            parts.append("·")
        parts.append(r.name)
    return " ".join(parts)
