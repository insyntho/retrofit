"""Canonical Stage-I string workbench: pins -> polyline -> prune -> round -> ride -> taut.

This module is the *only* place where the continuous string is constructed. It follows the
owner's canonical workbench literally, with no tuned thresholds:

1. **Raw pins** - the normalized dots ``(tau, u_mean)`` from the measurement contract.
2. **Straight-line linkage** - the initial string is the polyline through every pin.
3. **Drop nodes that are too close & round the corners** - a pin is redundant when its
   vertical deviation from the chord of its neighbours is inside the *measured* observation
   noise ``sigma`` (vertical Ramer-Douglas-Peucker; ``sigma`` comes from replicates or from
   local polynomial pseudo-residuals, never from a magic constant). The surviving pins become
   the control polygon of a clamped cubic B-spline (chord-length Greville knots, Schoenberg
   1946). A cubic B-spline is exactly corner rounding: it is C^2, stays in the convex hull of
   the control polygon, and is *allowed to overshoot* the polyline between pins.
4. **Ride** - ``ride_path`` sends the physical Tracers along the exact spline
   (Rollercoaster + 2-axis Butterworth Gondola + TLS ruler).
5. **Pull taut** - arc length ``s`` is the pulled-taut coordinate (``progress = s / L`` in
   ``[0, 1]``) and the local stretch ``ds / dtau`` is the variable stroke width of the string
   once pulled straight. ``Ride.progress`` / ``Ride.stroke_width`` expose both.

Everything is expressed in the normalized ``[0, 1]`` frame, so the result is invariant to the
physical units of time and concentration.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from lib.curve.geometry import talbot_aspect
from lib.curve.pen import chord_greville_knots, estimate_noise
from lib.types import FloatArray, TraceData

# A cubic is the lowest-degree polynomial with continuous curvature (C^2): the minimal
# smoothness at which a plane curve has a well-defined signed bend everywhere.
_STRING_DEGREE = 3
# Numerical zero of float64 arithmetic (half the significand is the standard resolution at
# which two computed doubles are indistinguishable). Not a tuning constant: it only stops
# round-off from masquerading as a resolved node on exactly straight/noiseless data.
_EPS = float(np.sqrt(np.finfo(np.float64).eps))


def link_pins(tau: FloatArray, u: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Step 2: the straight-line linkage through the pins is the polyline itself."""
    return np.asarray(tau, dtype=np.float64), np.asarray(u, dtype=np.float64)


def rdp_keep_indices(tau: FloatArray, u: FloatArray, tolerance: float) -> np.ndarray:
    """Step 3a: vertical Ramer-Douglas-Peucker indices with a data-derived tolerance.

    A pin is dropped exactly when the polyline cannot distinguish it from the chord of its
    neighbours by more than ``tolerance`` in height. With ``tolerance = sigma`` (the measured
    noise) "too close" means "closer than the measurement can resolve" - there is no tuning
    constant. ``tolerance = 0`` keeps every pin that is not exactly collinear.
    """
    tx = np.asarray(tau, dtype=np.float64)
    uy = np.asarray(u, dtype=np.float64)
    n = tx.size
    if n <= 2:
        return np.arange(n, dtype=np.int64)

    tol = max(float(tolerance), 0.0)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        span = tx[j] - tx[i]
        if span <= 0.0:
            continue
        frac = (tx[i + 1 : j] - tx[i]) / span
        chord = uy[i] + frac * (uy[j] - uy[i])
        dev = np.abs(uy[i + 1 : j] - chord)
        k = int(np.argmax(dev))
        if dev[k] > tol:
            idx = i + 1 + k
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return np.flatnonzero(keep).astype(np.int64)


def round_corners(
    tau_ctrl: FloatArray,
    u_ctrl: FloatArray,
    *,
    kx: float = 1.0,
    ky: float = 1.0,
) -> tuple[BSpline, BSpline]:
    """Step 3b: round the polyline corners with a clamped cubic B-spline.

    The surviving pins are the control polygon; chord-length Greville knots make the spline
    parameter follow the string itself. The curve is C^2, stays in the convex hull of the
    polygon (it cannot invent a peak the pins do not support), and rounds every corner.
    """
    xc = np.asarray(tau_ctrl, dtype=np.float64) * kx
    yc = np.asarray(u_ctrl, dtype=np.float64) * ky
    if xc.size == 2:
        # Two pins: the rounded string is just the segment, written as one cubic piece so
        # the ride can still take two exact derivatives.
        knots = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        return (
            BSpline(knots, np.linspace(xc[0], xc[1], 4), 3),
            BSpline(knots, np.linspace(yc[0], yc[1], 4), 3),
        )
    degree = max(2, min(_STRING_DEGREE, xc.size - 1))
    knots = chord_greville_knots(xc, yc, degree)
    return BSpline(knots, xc, degree), BSpline(knots, yc, degree)


@dataclass(frozen=True, slots=True)
class StringWorkbench:
    """Stage-I string before the ride: pins, pruned nodes, spline, and data-derived scales."""

    pins_tau: FloatArray
    pins_u: FloatArray
    kept_tau: FloatArray
    kept_u: FloatArray
    spline_x: BSpline
    spline_y: BSpline
    banking: float
    noise: float
    prune_tolerance: float
    rounding_error: float

    @property
    def kept_count(self) -> int:
        """Number of pins that survived the noise-resolution prune (control points)."""
        return int(self.kept_tau.size)

    @property
    def dropped_count(self) -> int:
        """Number of pins the string cannot distinguish from their neighbours."""
        return int(self.pins_tau.size - self.kept_tau.size)


def _rounded_at(
    tau: FloatArray,
    u: FloatArray,
    tolerance: float,
    *,
    kx: float,
    ky: float,
) -> tuple[np.ndarray, BSpline, BSpline, float]:
    """Prune at ``tolerance``, round the corners, and measure the deviation from the pins."""
    keep = rdp_keep_indices(tau, u, tolerance)
    kept_tau, kept_u = tau[keep], u[keep]
    spl_x, spl_y = round_corners(kept_tau, kept_u, kx=kx, ky=ky)

    q = np.linspace(0.0, 1.0, max(64, 4 * kept_tau.size), dtype=np.float64)
    x_eval = np.asarray(spl_x(q), dtype=np.float64) / kx
    y_eval = np.asarray(spl_y(q), dtype=np.float64) / ky
    y_poly = np.interp(x_eval, tau, u)
    return keep, spl_x, spl_y, float(np.max(np.abs(y_eval - y_poly)))


def build_string(trace: TraceData, *, denoise: bool = True) -> StringWorkbench:
    """Run steps 1-3 of the canonical workbench on one normalized trace.

    ``denoise=False`` keeps every pin (noise tolerance zero), which is the exact interpolation
    used for ground-truth curves; the corner rounding is identical in both cases.

    When denoising, the prune tolerance starts at the measured noise ``sigma`` (the largest
    prune the data can justify) and is *bisected downward* until the rounded string stays
    within ``sigma`` of the pin polyline. This keeps the maximum parsimony that is still
    consistent with the measurements - the resolution of the bisection is machine precision,
    not a tuning constant.
    """
    tau = np.asarray(trace.tau, dtype=np.float64)
    u = np.asarray(trace.u_mean, dtype=np.float64)
    priority, height = link_pins(tau, u)

    noise = estimate_noise(tau, u, replicate_var=trace.replicate_var)
    banking = talbot_aspect(priority, height)
    kx, ky = 1.0 / np.sqrt(banking), np.sqrt(banking)
    floor = _EPS * max(float(np.ptp(height)), 1.0)

    if not denoise:
        keep, spl_x, spl_y, rounding = _rounded_at(
            priority, height, 0.0, kx=kx, ky=ky
        )
        tolerance = 0.0
    else:
        # The string must stay within the measurement band (noise, or float64's own
        # resolution when the data are exact). That band is the only acceptance criterion.
        band = max(float(noise), floor)
        keep, spl_x, spl_y, rounding = _rounded_at(priority, height, 0.0, kx=kx, ky=ky)
        tolerance = 0.0
        if rounding <= band:
            cand = _rounded_at(priority, height, band, kx=kx, ky=ky)
            if cand[3] <= band:
                keep, spl_x, spl_y, rounding = cand
                tolerance = band
            else:
                lo = 0.0
                hi = band
                while hi - lo > _EPS * max(hi, 1.0):
                    mid = 0.5 * (lo + hi)
                    cand = _rounded_at(priority, height, mid, kx=kx, ky=ky)
                    if cand[3] <= band:
                        lo = mid
                        keep, spl_x, spl_y, rounding = cand
                        tolerance = mid
                    else:
                        hi = mid

    kept_tau, kept_u = priority[keep], height[keep]
    return StringWorkbench(
        pins_tau=priority,
        pins_u=height,
        kept_tau=kept_tau,
        kept_u=kept_u,
        spline_x=spl_x,
        spline_y=spl_y,
        banking=float(banking),
        noise=float(noise),
        prune_tolerance=float(tolerance),
        rounding_error=float(rounding),
    )


__all__ = [
    "StringWorkbench",
    "build_string",
    "link_pins",
    "rdp_keep_indices",
    "round_corners",
]
