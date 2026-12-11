"""Dots -> straight segments -> C2 interpolating rail, parametrised by arc length."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

FRAME_W = 2.0


@dataclass
class Rail:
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


def build_rail(t, y, n: int = 1024, dense: int = 8000, y_span: float | None = None) -> Rail:
    t, y = np.asarray(t, float), np.asarray(y, float)
    spline = CubicSpline(t, y, bc_type="natural")
    sx = FRAME_W / (t[-1] - t[0])
    sy = 1.0 / max(np.ptp(y) if y_span is None else y_span, 1e-12)
    tt = np.linspace(t[0], t[-1], dense)
    d1 = spline(tt, 1) * sy / sx
    d2 = spline(tt, 2) * sy / sx**2
    ds = np.sqrt(1 + d1**2)
    sc = np.concatenate([[0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(tt) * sx)])
    s = np.linspace(0, sc[-1], n)
    return Rail(
        t,
        y,
        spline,
        s,
        np.interp(s, sc, np.arctan(d1)),
        np.interp(s, sc, d2 / ds**3),
        np.interp(s, sc, tt),
    )


def frame_kappa(t, y, d1, d2, t_span, y_span):
    sx, sy = FRAME_W / t_span, 1.0 / max(y_span, 1e-12)
    g1 = d1 * sy / sx
    return d2 * sy / sx**2 / (1 + g1**2) ** 1.5
