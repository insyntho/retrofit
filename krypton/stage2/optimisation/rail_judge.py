"""Judge, spline only. The question it answers: "which short formula IS this spline?"

For each fitted tree, on the dense grid over the whole box:
  word  the tree's curve word (letters = sign of y', sign of y'', runs collapsed) must equal the rail's word
  gap   RMS of tree - rail (box units)
  k     how many numbers the tree uses; it must be fewer than the rail's own (the rail is pinned by one number per
        knot, so a tree with that many or more is not a shorter name for it, it is the spline again)
Pick: among trees that spell the rail's word with k below the rail's count, the fewest numbers whose gap is within
NEAR x the best such gap. If no tree spells the word, the smallest gap wins and is flagged word_ok=False.
NEAR (how close to the best gap counts as a tie) and TINY (smallest lobe that counts as a letter) are the knobs. No dots are read here; len(rail.t_dots) is only the rail's knot count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.stage1.preprocess.rail import Rail
from krypton.stage2.fitting.fitter import FitResult

NEAR = 1.5
TINY = 0.02
GAP_FLOOR = 1e-4


def curve_word(y: np.ndarray, t: np.ndarray) -> str:
    """Letters (sign y', sign y'') along the curve, runs collapsed. A run whose heading turns less than TINY of the
    whole curve's turning is dropped (a 0.3 degree lobe at a rail end is not a letter; float noise on a straight
    line is not either). Same rule for the rail and for every tree."""
    d1 = np.gradient(y, t)
    d2 = np.gradient(d1, t)
    head = np.arctan(d1)
    L = np.where(d1 >= 0, np.where(d2 >= 0, "A", "B"), np.where(d2 < 0, "C", "D"))
    runs = []  # (letter, turn)
    i = 0
    while i < len(L):
        j = i
        while j < len(L) and L[j] == L[i]:
            j += 1
        runs.append((str(L[i]), float(abs(head[min(j, len(L) - 1)] - head[i]))))
        i = j
    total = sum(r[1] for r in runs)
    if total < 1e-6:
        return "ε"
    out = []
    for letter, turn in runs:
        if turn < TINY * total:
            continue
        if not out or out[-1] != letter:
            out.append(letter)
    return "".join(out) or "ε"


@dataclass
class RailScore:
    fit: FitResult
    word: str
    word_ok: bool
    gap: float
    k_honest: int
    shorter: bool
    score: float  # rank position as a float (0 = chosen), kept for old report code


def select_best_rail(fits: list[FitResult], rail: Rail) -> tuple[list[RailScore], str]:
    td = fits[0].t_dense if fits else np.linspace(0, 1, 512)
    rail_word = curve_word(rail.spline(td), td)
    n_rail = len(rail.t_dots)
    rows = []
    for f in fits:
        ok_num = np.all(np.isfinite(f.y_rail_hat)) and np.isfinite(f.rail_rmse)
        w = curve_word(f.y_rail_hat, f.t_dense) if ok_num else "?"
        rows.append(RailScore(fit=f, word=w, word_ok=(w == rail_word), gap=float(f.rail_rmse) if ok_num else np.inf,
                              k_honest=f.k_honest, shorter=f.k_honest < n_rail, score=0.0))
    good = [r for r in rows if r.word_ok and r.shorter and not r.fit.saturated]
    if good:
        best_gap = min(r.gap for r in good)
        ok = [r for r in good if r.gap <= NEAR * best_gap + GAP_FLOOR]
        pick = min(ok, key=lambda r: (r.k_honest, r.gap))
    else:
        pick = min(rows, key=lambda r: (r.gap, r.k_honest))
    rest = sorted([r for r in rows if r is not pick], key=lambda r: (not (r.word_ok and r.shorter), r.gap, r.k_honest))
    ranked = [pick] + rest
    for i, r in enumerate(ranked):
        r.score = float(i)
    return ranked, rail_word


# ----------------------------------------------------------------------------------------------------------
# Band judge (Edy 12-15: "the real metric is to match the spline at least ... never score less than it. But we
# can score better. A simple spline may do stupid stuff").
#
# Two rails through the same pins: the cubic (C2, the one the runes are read on) and a shape-preserving one
# (PCHIP, Fritsch-Carlson: between two pins it never turns back, so it never overshoots or invents a bump).
# Where they agree the shape is forced; where they differ, one of them is making something up.
# A tree is allowed if it stays inside the band between the two rails (+ MARGIN) everywhere and its word is the
# cubic's word or the cubic's word with letters dropped (it may skip the cubic's inventions, never add its own).
# Why the band: for any curve T and any point x between a and b, |x - T| <= max(|a - T|, |b - T|), so a tree in
# the band is never further from anything than the worse of the two rails at that time. Strictly "never worse
# than the cubic" everywhere is only true for the cubic itself, so if no tree passes, the answer IS the cubic.
# Among passing trees: fewest numbers, then shortest word, then closest to the cubic.
# ----------------------------------------------------------------------------------------------------------
MARGIN = 0.005


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


def shape_rail(rail: Rail):
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(rail.t_dots, rail.y_dots, extrapolate=True)


def select_best_band(fits: list[FitResult], rail: Rail) -> tuple[list[RailScore], str, bool]:
    td = fits[0].t_dense if fits else np.linspace(0, 1, 512)
    yc = rail.spline(td)
    ys = shape_rail(rail)(td)
    lo, hi = np.minimum(yc, ys) - MARGIN, np.maximum(yc, ys) + MARGIN
    rail_word = curve_word(yc, td)
    n_rail = len(rail.t_dots)
    rows, passed = [], []
    for f in fits:
        ok_num = bool(np.all(np.isfinite(f.y_rail_hat)) and np.isfinite(f.rail_rmse))
        w = curve_word(f.y_rail_hat, f.t_dense) if ok_num else "?"
        excess = float(np.max(np.maximum(lo - f.y_rail_hat, f.y_rail_hat - hi))) + MARGIN if ok_num else np.inf
        in_band = ok_num and excess <= MARGIN
        r = RailScore(fit=f, word=w, word_ok=ok_num and _is_subsequence(w, rail_word),
                      gap=float(f.rail_rmse) if ok_num else np.inf, k_honest=f.k_honest,
                      shorter=f.k_honest < n_rail, score=0.0)
        r.in_band = in_band  # type: ignore[attr-defined]
        r.excess = excess  # type: ignore[attr-defined]  how far outside the bare band (no margin) it goes, box units
        rows.append(r)
        if in_band and r.word_ok and r.shorter and not f.saturated:
            passed.append(r)
    if passed:
        pick = min(passed, key=lambda r: (r.k_honest, len(r.word), r.gap))
    else:
        pick = min(rows, key=lambda r: (r.gap, r.k_honest))
    ranked = [pick] + sorted([r for r in rows if r is not pick], key=lambda r: (not getattr(r, "in_band"), r.gap))
    for i, r in enumerate(ranked):
        r.score = float(i)
    return ranked, rail_word, bool(passed)
