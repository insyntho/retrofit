"""Minimal physical Tracer on a cubic B-spline: Rollercoaster + 2-axis Gondola + TLS Ruler.

Two independent cars ride the Talbot-banked spline ``(x(q), y(q))`` in parallel with zero free
constants:

* **Rollercoaster** (gravity along -Y, exact analytic energy conservation):
  ``v_c^2 = 1 + 2 * (y_max - y)`` (speed 1 at the crest, faster in valleys), reading
  ``coaster_speed = v_c``, ``coaster_tan = -sin(heading)``, and
  ``coaster_norm = cos(heading) + v_c^2 * bend``.
* **Gondola** (rides at the coaster's energy speed ``v_c``, in ride time ``dt = ds / v_c``):
  2-axis linear underdamped cabin (logarithmic decrement 1 per cycle, ``zeta ~= 0.157``,
  natural frequency ``2*pi`` = 1 cycle per arena unit at crest speed) driven by the string
  tangent ``T(s) = (cos(heading), sin(heading))``. Solving
  ``p'' + 2*zeta*omega*p' + omega^2*(p - T) = 0`` in time with ``p(0) = T(0), p'(0) = 0`` gives
  ``swing_x = -p_x'`` and ``swing_y = -p_y'``. The cabin rings after a bend and the ring dies
  out (owner, 2026-12-09: "don't let it wobble forever. ammortize it").
* **Jerk**: ``jerk_tan = d(coaster_tan)/dt`` and ``jerk_norm = d(coaster_norm)/dt``, exact from
  the cubic's third derivative.
* **Ruler strip**: 0th-derivative orthogonal Total-Least-Squares deviation above the unit-arena
  45-degree arch cut.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from lib.types import FloatArray

_CRUISE = 1.0
# Cabin damping. Owner, 2026-12-09: "don't let it wobble forever. ammortize it". So the cabin
# must ring (underdamped) and then die out. We fix the one natural unit of decay: the swing
# amplitude drops by a factor e per damped period (logarithmic decrement delta = 1 neper).
# delta = 2*pi*zeta / sqrt(1 - zeta^2) = 1  =>  zeta = 1 / sqrt(1 + 4*pi^2) ~= 0.157.
# A bend therefore leaves about one visible ring behind it, never a forever-wobble.
# (Replaces the Butterworth zeta = 1/sqrt(2), which barely rings at all.)
_CABIN_DECREMENT = 1.0
_CABIN_DAMPING = _CABIN_DECREMENT / math.sqrt(_CABIN_DECREMENT**2 + 4.0 * math.pi**2)
# One natural cycle per arena unit at crest speed (v = 1).
_CABIN_OMEGA = 2.0 * math.pi
_CHEBYSHEV_FOOT_DIV = 6.0
_ARCH_BEND = (math.pi / 4.0) / math.sqrt(2.0)
_LEGENDRE_P2_DIV = 12.0 * math.sqrt(5.0)
_RULER_BINS = 256


def ruler_profile_on_grid(
    xg: FloatArray, yg: FloatArray
) -> tuple[FloatArray, float, float]:
    """0th-derivative orthogonal Total-Least-Squares (Pearson 1901) ruler profile on uniform s-grid.

    Given ``M + 1`` points ``(xg, yg)`` spaced uniformly by arc length along ``[0, L]``, returns
    ``(R, cut, w_foot_len)`` at the ``M`` bin midpoints:
    * ``e_left(s)``: monotone orthogonal RMS residual of a straight ruler pushed in from ``s = 0``;
    * ``e_right(s)``: monotone orthogonal RMS residual of a straight ruler pushed in from ``s = L``;
    * ``e_hinge(s)``: orthogonal RMS residual of a local ruler of width ``W_foot`` at ``s``;
    * ``R(s) = max(min(e_left(s), e_right(s)), e_hinge(s))``.
    """
    m = xg.size - 1
    ds = np.hypot(np.diff(xg), np.diff(yg))
    total_len = float(np.sum(ds))
    if m < 4 or total_len <= 1e-12:
        return np.zeros(max(m, 1), dtype=np.float64), 0.0, 0.0

    h = total_len / m
    xm = 0.5 * (xg[:-1] + xg[1:]) - float(xg[0])
    ym = 0.5 * (yg[:-1] + yg[1:]) - float(yg[0])
    eps_tol = 64.0 * float(np.finfo(np.float64).eps)

    def _csum(arr: FloatArray) -> FloatArray:
        out = np.empty(m + 1, dtype=np.float64)
        out[0] = 0.0
        np.cumsum(arr * h, out=out[1:])
        return out

    cx, cy = _csum(xm), _csum(ym)
    cxx, cyy, cxy = _csum(xm * xm), _csum(ym * ym), _csum(xm * ym)

    def _tls(i0: FloatArray, i1: FloatArray) -> FloatArray:
        span = np.maximum((i1 - i0) * h, 1e-12)
        mx = (cx[i1] - cx[i0]) / span
        my = (cy[i1] - cy[i0]) / span
        sxx = np.maximum(0.0, (cxx[i1] - cxx[i0]) / span - mx * mx)
        syy = np.maximum(0.0, (cyy[i1] - cyy[i0]) / span - my * my)
        sxy = (cxy[i1] - cxy[i0]) / span - mx * my
        trace_cov = sxx + syy
        lam_min = 0.5 * (trace_cov - np.hypot(sxx - syy, 2.0 * sxy))
        lam_min = np.where(lam_min > eps_tol * (trace_cov + mx * mx + my * my), lam_min, 0.0)
        return np.sqrt(lam_min)

    w_foot = max(6, round(m / _CHEBYSHEV_FOOT_DIV))
    w_foot_len = w_foot * h
    idx = np.arange(m, dtype=np.int64)
    zeros = np.zeros(m, dtype=np.int64)
    full = np.full(m, m, dtype=np.int64)

    e_left = np.maximum.accumulate(_tls(zeros, idx + 1))
    e_right = np.maximum.accumulate(_tls(idx, full)[::-1])[::-1]

    half = max(2, w_foot // 2)
    e_hinge = np.zeros(m, dtype=np.float64)
    if m > 2 * half:
        interior = np.arange(half, m - half, dtype=np.int64)
        e_hinge[interior] = _tls(interior - half, interior + half)

    prof = np.maximum(np.minimum(e_left, e_right), e_hinge)
    cut = _ARCH_BEND * (w_foot_len * w_foot_len) / _LEGENDRE_P2_DIV
    return prof, cut, w_foot_len


def _gondola_2axis(
    s: FloatArray,
    tx: FloatArray,
    ty: FloatArray,
    speed: FloatArray | None = None,
    omega: float = _CABIN_OMEGA,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Integrate the 2-axis underdamped cabin along arc length ``s`` via RK4.

    The cabin lives in ride time, not arc length: the car moves at ``speed(s)`` (the
    rollercoaster's energy speed), so ``d/ds = (1 / v) d/dt``. A fast plunge into a bend
    turns the tangent faster in time and kicks the cabin harder.

    Returns ``(swing_x, swing_y, energy)`` where ``swing = -dp/dt`` and
    ``energy = |dp/dt|^2 + omega^2 |p - T|^2`` (kinetic + spring, per unit mass).
    """
    n = s.size
    swing_x = np.zeros(n, dtype=np.float64)
    swing_y = np.zeros(n, dtype=np.float64)
    energy = np.zeros(n, dtype=np.float64)
    if n < 2 or omega <= 0.0:
        return swing_x, swing_y, energy
    v = np.ones(n, dtype=np.float64) if speed is None else np.asarray(speed, dtype=np.float64)

    w2 = omega * omega
    two_zw = 2.0 * _CABIN_DAMPING * omega
    px, qx = float(tx[0]), 0.0
    py, qy = float(ty[0]), 0.0

    for i in range(n - 1):
        ds_tot = float(s[i + 1] - s[i])
        v0, v1 = float(v[i]), float(v[i + 1])
        if ds_tot <= 0.0:
            swing_x[i + 1] = -qx
            swing_y[i + 1] = -qy
            energy[i + 1] = energy[i]
            continue
        # Integrate in ride time: dt = ds / v over this step (trapezoid in 1/v).
        dt_tot = 0.5 * ds_tot * (1.0 / v0 + 1.0 / v1)
        n_sub = max(1, int(math.ceil(omega * dt_tot / 0.1)))
        h = dt_tot / n_sub
        tx0, ty0 = float(tx[i]), float(ty[i])
        dtx = (float(tx[i + 1]) - tx0) / n_sub
        dty = (float(ty[i + 1]) - ty0) / n_sub

        for j in range(n_sub):
            u0x, umx, u1x = tx0 + j * dtx, tx0 + (j + 0.5) * dtx, tx0 + (j + 1.0) * dtx
            u0y, umy, u1y = ty0 + j * dty, ty0 + (j + 0.5) * dty, ty0 + (j + 1.0) * dty

            k1_px, k1_qx = qx, -two_zw * qx - w2 * (px - u0x)
            k1_py, k1_qy = qy, -two_zw * qy - w2 * (py - u0y)

            px2, qx2 = px + 0.5 * h * k1_px, qx + 0.5 * h * k1_qx
            py2, qy2 = py + 0.5 * h * k1_py, qy + 0.5 * h * k1_qy
            k2_px, k2_qx = qx2, -two_zw * qx2 - w2 * (px2 - umx)
            k2_py, k2_qy = qy2, -two_zw * qy2 - w2 * (py2 - umy)

            px3, qx3 = px + 0.5 * h * k2_px, qx + 0.5 * h * k2_qx
            py3, qy3 = py + 0.5 * h * k2_py, qy + 0.5 * h * k2_qy
            k3_px, k3_qx = qx3, -two_zw * qx3 - w2 * (px3 - umx)
            k3_py, k3_qy = qy3, -two_zw * qy3 - w2 * (py3 - umy)

            px4, qx4 = px + h * k3_px, qx + h * k3_qx
            py4, qy4 = py + h * k3_py, qy + h * k3_qy
            k4_px, k4_qx = qx4, -two_zw * qx4 - w2 * (px4 - u1x)
            k4_py, k4_qy = qy4, -two_zw * qy4 - w2 * (py4 - u1y)

            px += (h / 6.0) * (k1_px + 2.0 * k2_px + 2.0 * k3_px + k4_px)
            qx += (h / 6.0) * (k1_qx + 2.0 * k2_qx + 2.0 * k3_qx + k4_qx)
            py += (h / 6.0) * (k1_py + 2.0 * k2_py + 2.0 * k3_py + k4_py)
            qy += (h / 6.0) * (k1_qy + 2.0 * k2_qy + 2.0 * k3_qy + k4_qy)

        swing_x[i + 1] = -qx
        swing_y[i + 1] = -qy
        dx, dy = px - float(tx[i + 1]), py - float(ty[i + 1])
        energy[i + 1] = qx * qx + qy * qy + w2 * (dx * dx + dy * dy)

    return swing_x, swing_y, energy


@dataclass(frozen=True, slots=True)
class Ride:
    """Canonical Stage-I Ride + Pulled-Taut 1-D Strip on the cubic B-spline.

    Order of operations:
    1. **Ride the spline** (Rollercoaster + 2-axis underdamped Gondola riding at the coaster's
       energy speed) to capture physical speed, felt G-force, jerk, and cabin swing/wobble.
    2. **Pull the string taut** along normalized arc length ``progress = s / L in [0, 1]``
       to obtain the 1-D **variable stroke width** (``stroke_width`` / ``ruler``, orthogonal
       Total-Least-Squares thickness) and feature segments ``hot``.
    """

    distance: FloatArray
    time: FloatArray
    height: FloatArray
    heading: FloatArray
    bend: FloatArray
    coaster_speed: FloatArray
    coaster_tan: FloatArray
    coaster_norm: FloatArray
    swing_x: FloatArray
    swing_y: FloatArray
    ruler: FloatArray
    hot: tuple[tuple[float, float], ...]
    # Ride clock t(s) = integral ds / v_c: how long the coaster has been on the track.
    clock: FloatArray | None = None
    # Rates of change of the two felt-acceleration components (training notes section 2):
    # jerk_tan = d(coaster_tan)/dt, jerk_norm = d(coaster_norm)/dt.
    jerk_tan: FloatArray | None = None
    jerk_norm: FloatArray | None = None
    # Cabin energy |dp/dt|^2 + omega^2 |p - T|^2 of the gondola riding forward.
    cabin_energy: FloatArray | None = None

    @property
    def progress(self) -> FloatArray:
        """Normalized pulled-taut arc-length coordinate ``s / L`` in ``[0, 1]``."""
        total = float(self.distance[-1]) if self.distance.size > 0 else 0.0
        if total <= 1e-12:
            return np.zeros_like(self.distance)
        return self.distance / total

    @property
    def stroke_width(self) -> FloatArray:
        """Variable felt-tip stroke width on the pulled-taut string (orthogonal TLS thickness)."""
        return self.ruler

    @property
    def swing(self) -> FloatArray:
        """Combined 2-axis gondola cabin deflection magnitude hypot(swing_x, swing_y)."""
        return np.hypot(self.swing_x, self.swing_y)

    def hot_segments(self) -> tuple[tuple[float, float], ...]:
        """Arc-length intervals where the stroke width exceeds the unit-arena 45-deg arch cut."""
        return self.hot

    def hot_windows(self) -> tuple[tuple[float, float], ...]:
        """The hot segments as normalized time windows (time start, time end)."""
        return tuple(
            (
                float(np.interp(a, self.distance, self.time)),
                float(np.interp(b, self.distance, self.time)),
            )
            for a, b in self.hot_segments()
        )


def ride_path(
    spl_x: BSpline,
    spl_y: BSpline,
    *,
    n_bins: int = _RULER_BINS,
) -> Ride:
    """Evaluate Rollercoaster, 2-axis Gondola, and TLS Ruler on the exact B-spline pair."""
    n_fine = max(4096, 8 * n_bins)
    q_fine = np.linspace(0.0, 1.0, n_fine + 1, dtype=np.float64)
    xf = np.asarray(spl_x(q_fine), dtype=np.float64)
    yf = np.asarray(spl_y(q_fine), dtype=np.float64)
    sf = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xf), np.diff(yf)))])
    total_len = float(sf[-1])
    if total_len <= 1e-12:
        z = np.zeros(2, dtype=np.float64)
        o = np.ones(2, dtype=np.float64)
        return Ride(z, xf[[0, -1]], yf[[0, -1]], z, z, o, z, o, z, z, z, ())

    # 1. Uniform arc-length grid for the 0th-derivative orthogonal TLS Ruler strip.
    sg = np.linspace(0.0, total_len, n_bins + 1, dtype=np.float64)
    qg = np.clip(np.interp(sg, sf, q_fine), 0.0, 1.0)
    qg[0], qg[-1] = 0.0, 1.0
    xg_r = np.asarray(spl_x(qg), dtype=np.float64)
    yg_r = np.asarray(spl_y(qg), dtype=np.float64)

    prof, cut, _ = ruler_profile_on_grid(xg_r, yg_r)
    s_mid = 0.5 * (sg[:-1] + sg[1:])

    v = prof - cut
    s_runs: list[tuple[float, float]] = []
    crossings: list[float] = []
    if np.any(v > 0.0):
        start: float | None = 0.0 if v[0] > 0.0 else None
        for i in range(v.size - 1):
            a, b = float(v[i]), float(v[i + 1])
            if (a > 0.0) != (b > 0.0):
                s_cross = float(s_mid[i] + (a / (a - b)) * (s_mid[i + 1] - s_mid[i]))
                crossings.append(s_cross)
                if b > 0.0:
                    start = s_cross
                elif start is not None:
                    s_runs.append((start, s_cross))
                    start = None
        if start is not None:
            s_runs.append((start, total_len))

    # 2. Subdivide any sharp-turn intervals (|Δheading| > 0.05 rad) and land on exact ruler edges.
    d1x = np.asarray(spl_x.derivative(1)(qg), dtype=np.float64)
    d1y = np.asarray(spl_y.derivative(1)(qg), dtype=np.float64)
    ang = np.unwrap(np.arctan2(d1y, d1x))
    extra: list[FloatArray] = [sg]
    if crossings:
        extra.append(np.asarray(crossings, dtype=np.float64))
    d_ang = np.abs(np.diff(ang))
    for i in np.flatnonzero(d_ang > 0.05):
        n_sub = int(math.ceil(float(d_ang[i]) / 0.04))
        extra.append(np.linspace(float(sg[i]), float(sg[i + 1]), n_sub + 1)[1:-1])
    s_eval = np.unique(np.concatenate(extra))

    q_eval = np.clip(np.interp(s_eval, sf, q_fine), 0.0, 1.0)
    q_eval[0], q_eval[-1] = 0.0, 1.0

    # Exact spline positions and 1st/2nd derivatives at s_eval.
    xg = np.asarray(spl_x(q_eval), dtype=np.float64)
    yg = np.asarray(spl_y(q_eval), dtype=np.float64)
    x1 = np.asarray(spl_x.derivative(1)(q_eval), dtype=np.float64)
    y1 = np.asarray(spl_y.derivative(1)(q_eval), dtype=np.float64)
    x2 = np.asarray(spl_x.derivative(2)(q_eval), dtype=np.float64)
    y2 = np.asarray(spl_y.derivative(2)(q_eval), dtype=np.float64)
    if spl_x.k >= 3:
        x3 = np.asarray(spl_x.derivative(3)(q_eval), dtype=np.float64)
        y3 = np.asarray(spl_y.derivative(3)(q_eval), dtype=np.float64)
    else:
        x3 = np.zeros_like(x2)
        y3 = np.zeros_like(y2)

    speed_q = np.maximum(np.hypot(x1, y1), 1e-12)
    tx = x1 / speed_q
    ty = y1 / speed_q
    heading = np.unwrap(np.arctan2(ty, tx))
    cross = x1 * y2 - y1 * x2
    bend = cross / (speed_q**3)
    # d(bend)/ds, exact from the cubic's third derivative.
    d_bend_dq = (x1 * y3 - y1 * x3) / speed_q**3 - 3.0 * cross * (x1 * x2 + y1 * y2) / speed_q**5
    bend_rate = d_bend_dq / speed_q

    # Car 1 (top): analytic energy-conserving Rollercoaster (g = 1, v_top = 1).
    y_max = max(float(np.max(yf)), float(np.max(yg)))
    v_c2 = _CRUISE * _CRUISE + 2.0 * np.maximum(0.0, y_max - yg)
    coaster_speed = np.sqrt(v_c2)
    coaster_tan = -ty
    coaster_norm = tx + v_c2 * bend

    # Ride clock: dt = ds / v.
    inv_v = 1.0 / coaster_speed
    clock = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(s_eval) * (inv_v[:-1] + inv_v[1:]))])

    # Jerk = rate of change of the felt acceleration, in ride time (d/dt = v d/ds), g = 1.
    # a_T = -sin(heading)            -> d/ds = -cos(heading) * bend
    # a_N = cos(heading) + v^2 * bend -> d/ds = -sin*bend - 2*sin*bend + v^2 * bend'
    #   (dv^2/ds = -2 dy/ds = -2 sin(heading) from energy conservation)
    jerk_tan = coaster_speed * (-tx * bend)
    jerk_norm = coaster_speed * (-3.0 * ty * bend + v_c2 * bend_rate)

    # Car 2 (bottom): 2-axis underdamped Gondola riding at the coaster's energy speed.
    swing_x, swing_y, cabin_energy = _gondola_2axis(s_eval, tx, ty, coaster_speed)
    ruler = np.interp(s_eval, s_mid, prof)

    return Ride(
        distance=s_eval,
        time=xg,
        height=yg,
        heading=heading,
        bend=bend,
        coaster_speed=coaster_speed,
        coaster_tan=coaster_tan,
        coaster_norm=coaster_norm,
        swing_x=swing_x,
        swing_y=swing_y,
        ruler=ruler,
        hot=tuple((a, b) for a, b in s_runs if b > a + 1e-12),
        clock=clock,
        jerk_tan=jerk_tan,
        jerk_norm=jerk_norm,
        cabin_energy=cabin_energy,
    )
