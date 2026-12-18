"""Read-only classical baselines (Natural Cubic Spline, PCHIP, Helium Tension Spline).

Used strictly for honest head-to-head benchmarking and visual overlays against
Hadron's evolutionary causal FK/IK Analog Object.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from hadron.gauge import GaugeSlice
from hadron.helium_baseline import build_object as build_helium_object


@dataclass
class BaselineCurve:
    """Evaluated baseline curve on a common dimensionless query grid."""

    name: str
    grid: np.ndarray
    f: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    min_raw: float = 0.0


def evaluate_baselines(gauge: GaugeSlice, grid: np.ndarray) -> dict[str, BaselineCurve]:
    """Evaluate Natural Cubic Spline, PCHIP, and Helium 3-pass Tension Spline on ``grid``."""
    q = np.asarray(grid, dtype=np.float64)
    tau = gauge.tau
    yn = gauge.yn

    # 1. Natural Cubic Spline (f''(0) = f''(1) = 0, unclamped so crashes are honest)
    cs = CubicSpline(tau, yn, bc_type="natural")
    f_cs = np.asarray(cs(q), dtype=np.float64)

    # 2. PCHIP (monotone Hermite — never rings, but flattens unseen peaks)
    pchip = PchipInterpolator(tau, yn)
    f_pchip = np.asarray(pchip(q), dtype=np.float64)

    # 3. Helium 3-pass adaptive positive C^2 tension smoothing spline + Wahba Valley
    h_obj = build_helium_object(gauge)
    f_hel = h_obj.eval(q)
    lo_hel, hi_hel = h_obj.eval_valley(q)

    return {
        "cubic": BaselineCurve(
            name="Cubic Spline",
            grid=q,
            f=f_cs,
            min_raw=float(np.min(f_cs)),
        ),
        "pchip": BaselineCurve(
            name="PCHIP",
            grid=q,
            f=f_pchip,
            min_raw=float(np.min(f_pchip)),
        ),
        "helium": BaselineCurve(
            name="Helium Tension",
            grid=q,
            f=f_hel,
            lower=lo_hel,
            upper=hi_hel,
            min_raw=float(h_obj.min_before_clip),
        ),
    }
