"""Standalone C2 cubic spline rail (not-a-knot ends) parameterized by arc length (N = 256)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

FRAME_W = 2.0


@dataclass
class Rail:
    t_dots: np.ndarray  # normalized dots in [0, 1]
    y_dots: np.ndarray  # normalized dots in [0, 1]
    t_min: float
    t_span: float
    y_min: float
    y_span: float
    spline: CubicSpline
    s: np.ndarray  # (N,) arc length
    theta: np.ndarray  # (N,) heading angle
    kappa: np.ndarray  # (N,) curvature
    t_of_s: np.ndarray  # (N,) normalized time in [0, 1]
    y_of_s: np.ndarray  # (N,) normalized value in [0, 1]

    @property
    def length(self) -> float:
        return float(self.s[-1])


def normalize_dots(t, y) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Sort dots, reject duplicates, and map into the [0, 1] x [0, 1] unit box."""
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if t_arr.ndim != 1 or y_arr.ndim != 1 or len(t_arr) != len(y_arr):
        raise ValueError("t and y must be 1D arrays of equal length")
    if len(t_arr) < 2:
        raise ValueError("Need at least 2 dots to build a rail")
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    y_arr = y_arr[order]
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Duplicate or non-increasing times are rejected (dots are exact)")
    t_min = float(t_arr[0])
    t_span = float(t_arr[-1] - t_min)
    y_min = float(y_arr.min())
    y_span = float(max(np.ptp(y_arr), 1e-12))
    tn = (t_arr - t_min) / t_span
    yn = (y_arr - y_min) / y_span
    return tn, yn, t_min, t_span, y_min, y_span


def build_rail(
    t,
    y,
    *,
    n: int = 256,
    dense: int = 4096,
    y_span_override: float | None = None,
) -> Rail:
    """Build a C2 cubic spline rail (not-a-knot ends) resampled uniformly by arc length."""
    tn, yn, t_min, t_span, y_min, y_span = normalize_dots(t, y)
    if y_span_override is not None:
        y_span = max(float(y_span_override), 1e-12)
        yn = (np.asarray(y, dtype=np.float64)[np.argsort(np.asarray(t, dtype=np.float64))] - y_min) / y_span

    # Ends come from the dots (not-a-knot: first/last two gaps share one cubic), not forced flat.
    # "natural" pinned the bend to 0 at both ends and erased real start bends (2026-12-14, see_it_ends.png).
    spline = CubicSpline(tn, yn, bc_type="not-a-knot" if len(tn) >= 4 else "natural")
    tt = np.linspace(0.0, 1.0, dense)
    # Frame aspect ratio: width FRAME_W, height 1.0
    sx = FRAME_W
    sy = 1.0
    d1 = spline(tt, 1) * sy / sx
    d2 = spline(tt, 2) * sy / (sx**2)
    ds = np.sqrt(1.0 + d1**2)
    sc = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(tt) * sx)])
    s = np.linspace(0.0, sc[-1], n)
    t_of_s = np.interp(s, sc, tt)
    y_of_s = spline(t_of_s)
    theta = np.interp(s, sc, np.arctan(d1))
    kappa = np.interp(s, sc, d2 / (ds**3))
    return Rail(
        t_dots=tn,
        y_dots=yn,
        t_min=t_min,
        t_span=t_span,
        y_min=y_min,
        y_span=y_span,
        spline=spline,
        s=s,
        theta=theta,
        kappa=kappa,
        t_of_s=t_of_s,
        y_of_s=y_of_s,
    )
