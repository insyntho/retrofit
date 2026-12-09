"""Box rules seen through a chosen lens (aspect), for the "which boxes identify runes" ablation.

Every rule reads the STRING (the smoothed path), never the dots. The string is resampled on a
uniform time grid, y is min-max normalized to [0, 1] and time is stretched to ``aspect`` wide
(aspect 2 = a 2:1 screen, what labellers see). Curvature depends on that choice, so the same
rule gives different boxes through different lenses.

Rules:
  mid90   - per bend (between inflections, turning >= pi/8): the middle 90% of its turning
            (the repo's bend_boxes rule, calibrated on Edy's drawings).
  kavg    - inside real bends, blue where |bend| > the string's own average turning per length
            (math thread, 12-09: no tuned number; a straight line is all red).
"""

from __future__ import annotations

import math

import numpy as np

from lib.curve.geometry import talbot_aspect

N_FINE = 1024
N_BOX = 128  # uniform-time grid the masks live on
ASPECTS = (1.0, 2.0, 3.0, "talbot")
RULES = ("mid90", "kavg")
VARIANTS = tuple(f"{r}@{a}" for r in RULES for a in ASPECTS)


def string_on_time(time: np.ndarray, height: np.ndarray, n: int = N_FINE) -> np.ndarray:
    """(3, n): the string's y, dy/dt, d2y/dt2 on a uniform time grid, y scaled to [0, 1].

    The string's own dense samples are re-splined (C2) so curvature isn't polyline noise."""
    from scipy.interpolate import CubicSpline

    t = (time - time[0]) / max(float(time[-1] - time[0]), 1e-12)
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    cs = CubicSpline(t[keep], height[keep])
    tt = np.linspace(0.0, 1.0, n)
    y, d1, d2 = cs(tt), cs(tt, 1), cs(tt, 2)
    sc = max(float(np.ptp(y)), 1e-12)
    return (np.stack([y - y.min(), d1, d2]) / sc).astype(np.float64)


def _geom(yd: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    y, d1, d2 = yd[0], yd[1] / aspect, yd[2] / (aspect * aspect)  # x = aspect * t
    n = y.size
    x = np.linspace(0.0, aspect, n)
    k = d2 / np.power(1.0 + d1 * d1, 1.5)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return s, k


def _bends(s: np.ndarray, k: np.ndarray, min_turn: float = math.pi / 8):  # noqa: ANN202
    ak = np.abs(k)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ak[1:] + ak[:-1]) * np.diff(s))])
    sg = np.sign(k)
    cuts = [0, *list(np.flatnonzero(sg[1:] * sg[:-1] < 0) + 1), k.size - 1]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a and cum[b] - cum[a] >= min_turn], cum


def mask(y: np.ndarray, rule: str, aspect: float | str) -> np.ndarray:
    """Blue (1) / red (0) on the uniform-time N_BOX grid."""
    if aspect == "talbot":
        # Talbot banking gives height/width for the curve's own units: width 1, height 1 -> a.
        a = talbot_aspect(np.linspace(0.0, 1.0, y.shape[1]), y[0])
        aspect = 1.0 / max(a, 1e-6)
    s, k = _geom(y, float(aspect))
    B, cum = _bends(s, k)
    m = np.zeros(y.shape[1], bool)
    if rule == "mid90":
        for a, b in B:
            T = cum[b] - cum[a]
            c = cum[a : b + 1]
            lo = np.searchsorted(c, cum[a] + 0.05 * T) + a
            hi = np.searchsorted(c, cum[b] - 0.05 * T) + a
            m[lo:hi] = True
    elif rule == "kavg":
        avg = cum[-1] / max(s[-1], 1e-12)
        for a, b in B:
            m[a : b + 1] = np.abs(k[a : b + 1]) > avg
    else:
        raise ValueError(rule)
    idx = np.linspace(0, y.shape[1] - 1, N_BOX).round().astype(int)
    return m[idx].astype(np.float32)


def all_masks(y: np.ndarray) -> np.ndarray:
    return np.stack([mask(y, v.split("@")[0], v.split("@")[1] if v.endswith("talbot") else float(v.split("@")[1]))
                     for v in VARIANTS])
