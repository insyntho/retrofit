"""Dots -> the rail: the natural cubic C2 spline through every dot, parametrised by arc length.

The dots are exact, so the rail passes through every one of them. Between dots it is the
unique C2 piecewise cubic with zero curvature at both ends (natural boundary conditions).

Geometry is measured in a fixed frame: the time window is stretched to width FRAME_W and the
value range to height 1, so slopes, headings and curvatures do not depend on the units of
the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

FRAME_W = 2.0
RAIL_SAMPLES = 1024
DENSE_SAMPLES = 8000


@dataclass(frozen=True)
class Rail:
    """A rail sampled uniformly in arc length s.

    t, y        the dots the rail passes through
    spline      y(t), natural cubic
    s           arc length samples (uniform)
    theta       heading at each s (radians, in the frame)
    kappa       signed curvature, averaged over each sample's cell (in the frame): the turning
                of the heading across the cell divided by its length. So the heading is
                exactly the running sum of kappa times the cell lengths (cells(s)), even
                where a bend is sharper than the sample spacing.
    t_of_s      time at each s
    """

    t: np.ndarray
    y: np.ndarray
    spline: CubicSpline
    s: np.ndarray
    theta: np.ndarray
    kappa: np.ndarray
    t_of_s: np.ndarray

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def s_of_t(self, t) -> np.ndarray:
        return np.interp(t, self.t_of_s, self.s)


def frame_scales(t_span: float, y_span: float) -> tuple[float, float]:
    return FRAME_W / t_span, 1.0 / max(y_span, 1e-12)


def build_rail(
    t, y, n: int = RAIL_SAMPLES, y_span: float | None = None, t_span: float | None = None
) -> Rail:
    """Natural cubic through (t, y), resampled uniformly in arc length.

    y_span and t_span fix the frame (height 1 for y_span, width FRAME_W for t_span); by default
    they are the dots' own value range and time range. A piece of a box is read in the box's
    frame by passing the box's spans, so its bends turn by the same angles as in the box.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    if np.any(np.diff(t) <= 0):
        raise ValueError("dot times must be strictly increasing")
    spline = CubicSpline(t, y, bc_type="natural")
    sx, sy = frame_scales(
        t[-1] - t[0] if t_span is None else t_span, np.ptp(y) if y_span is None else y_span
    )
    tt = np.linspace(t[0], t[-1], DENSE_SAMPLES)
    d1 = spline(tt, 1) * sy / sx
    ds = np.sqrt(1 + d1**2)
    s_dense = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(tt) * sx)])
    s = np.linspace(0.0, s_dense[-1], n)
    theta_dense = np.arctan(d1)
    edges = cell_edges(s)
    turn = np.diff(np.interp(edges, s_dense, theta_dense))
    return Rail(
        t=t,
        y=y,
        spline=spline,
        s=s,
        theta=np.interp(s, s_dense, theta_dense),
        kappa=turn / np.diff(edges),
        t_of_s=np.interp(s, s_dense, tt),
    )


def cell_edges(s: np.ndarray) -> np.ndarray:
    """Edges of the cells around uniform samples s: midpoints, clipped to [s0, s_end]."""
    mid = 0.5 * (s[1:] + s[:-1])
    return np.concatenate([[s[0]], mid, [s[-1]]])
