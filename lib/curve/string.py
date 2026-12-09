"""Canonical Stage-I string workbench: pins -> polyline -> prune -> round -> ride -> taut.

This module is the *only* place where the continuous string is constructed. It follows the
owner's canonical workbench literally, with no tuned thresholds:

1. **Raw pins** - the normalized dots ``(tau, u_mean)`` from the measurement contract.
2. **Straight-line linkage** - the initial string is the polyline through every pin.
3. **Round the corners** - the dots are exact (owner, 2026-12-09: "we assume the dots are
   "perfect" and that there is no noise"). Pins that lie exactly on the line through their
   neighbours add nothing and are dropped; a C^2 cubic then goes *through* every remaining pin
   and is free to overshoot between them.
4. **Ride** - ``ride_path`` sends the coaster and the gondola along the exact string.
5. **Pull taut** - arc length ``s`` is the pulled-taut coordinate (``progress = s / L`` in
   ``[0, 1]``) and the local stretch ``ds / dtau`` is the variable stroke width of the string
   once pulled straight. ``Ride.progress`` / ``Ride.stroke_width`` expose both.

Everything is expressed in the normalized ``[0, 1]`` frame, so the result is invariant to the
physical units of time and concentration.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from lib.curve.geometry import talbot_aspect
from lib.curve.pen import estimate_noise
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
    """Step 3: round the polyline's corners with a cubic that passes through every pin.

    Owner, 2026-12-09: "we assume the dots are "perfect" and that there is no noise. that is
    one assumption we make." So the pins are points the string goes *through*, not magnets.
    Between pins the cubic is free to swing past them (overshoot allowed), which is how a peak
    that falls between two pins gets put where the neighbouring slopes say it is.

    The string is parameterized by time itself (``q`` = normalized time), so ``x(q)`` is a
    straight line and ``y(q)`` is the not-a-knot interpolating cubic through the pins. (The
    previous control-point B-spline with chord-length knots shaved peaks and pushed them toward
    the steeper side: a sine crest at 0.167 came out at 0.177.)
    """
    xc = np.asarray(tau_ctrl, dtype=np.float64) * kx
    yc = np.asarray(u_ctrl, dtype=np.float64) * ky
    lin = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    spl_x = BSpline(lin, np.linspace(xc[0], xc[-1], 4), 3)
    if xc.size == 2:
        return spl_x, BSpline(lin, np.linspace(yc[0], yc[1], 4), 3)
    q = (xc - xc[0]) / (xc[-1] - xc[0])
    degree = max(2, min(_STRING_DEGREE, xc.size - 1))
    spl_y = make_interp_spline(q, yc, k=degree)
    if degree < 3:
        # Raise to a cubic representation so the ride can always take three derivatives.
        dense = np.linspace(0.0, 1.0, 64)
        spl_y = make_interp_spline(dense, spl_y(dense), k=3)
    return spl_x, spl_y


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


def build_string(trace: TraceData, *, denoise: bool = False) -> StringWorkbench:
    """Run steps 1-3 of the canonical workbench on one normalized trace.

    Owner, 2026-12-09, verbatim: "we assume the dots are "perfect" and that there is no noise.
    that is one assumption we make. it always has to follow the same thing / raw points ->
    connect with 1D straight lines -> smoothing and whatever".

    So: pins -> polyline -> drop only pins that lie exactly on the line through their
    neighbours (they add nothing) -> a cubic through the rest. ``denoise`` is kept for API
    compatibility and has no effect. ``noise`` is still estimated and reported for Stage II,
    but it does not shape the string.
    """
    del denoise
    tau = np.asarray(trace.tau, dtype=np.float64)
    u = np.asarray(trace.u_mean, dtype=np.float64)
    priority, height = link_pins(tau, u)

    noise = estimate_noise(tau, u, replicate_var=trace.replicate_var)
    banking = talbot_aspect(priority, height)
    kx, ky = 1.0 / np.sqrt(banking), np.sqrt(banking)
    floor = _EPS * max(float(np.ptp(height)), 1.0)

    keep, spl_x, spl_y, rounding = _rounded_at(priority, height, floor, kx=kx, ky=ky)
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
        prune_tolerance=float(floor),
        rounding_error=float(rounding),
    )


__all__ = [
    "StringWorkbench",
    "build_string",
    "link_pins",
    "rdp_keep_indices",
    "round_corners",
]
