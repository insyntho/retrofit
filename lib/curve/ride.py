"""Physical Tracer on a cubic B-spline: Rollercoaster + Gondola, and the heat they feel.

Two independent cars ride the Talbot-banked spline ``(x(q), y(q))`` in parallel with zero free
constants:

* **Rollercoaster** (gravity along -Y, exact analytic energy conservation):
  ``v_c^2 = 1 + 2 * (y_max - y)`` (speed 1 at the crest, faster in valleys), reading
  ``coaster_speed = v_c``, ``coaster_tan = -sin(heading)``, and
  ``coaster_norm = cos(heading) + v_c^2 * bend``.
* **Gondola** (rides at the coaster's energy speed ``v_c``, in ride time ``dt = ds / v_c``):
  a damped cabin hanging off the car, angle ``psi`` off its rest (perpendicular to the track),
  ``psi'' + 2 zeta omega psi' + omega^2 psi = -dOmega/dt`` with ``Omega = bend * v_c`` the car's
  turn rate. Logarithmic decrement 1 per cycle (``zeta ~= 0.157``), natural frequency ``2*pi``
  (1 cycle per arena unit at crest speed). Only *changes* in turning kick it; then it rings and
  dies out (owner, 2026-12-09: "don't let it wobble forever. ammortize it"). Ridden forward
  and backward on the same string so a bend's ring covers both flanks.
  ``swing_x = psi``, ``swing_y = psi' / omega``; ``swing`` = wobble amplitude.
* **Heat / stroke width**: heat = cabin wobble energy (forward + backward);
  ``stroke_width = sqrt(heat)``; ``hot`` = heat bursts sized by the cabin's own decay.
* **Jerk**: ``jerk_tan = d(coaster_tan)/dt`` and ``jerk_norm = d(coaster_norm)/dt``, exact from
  the cubic's third derivative.
* **Ruler**: 0th-derivative orthogonal Total-Least-Squares deviation (kept as a channel; it no
  longer defines the stroke width or the hot segments).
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
# Fallback natural frequency: one cycle per arena unit at crest speed (v = 1). ``ride_path``
# overrides it from the string's geometry (see ``_cabin_omega_geom``).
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


def _gondola(
    s: FloatArray,
    turn_rate_s: FloatArray,
    speed: FloatArray | None = None,
    omega: float = _CABIN_OMEGA,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The gondola cabin, in the car's frame, ridden in ride time at the coaster's speed.

    ``turn_rate_s`` is the track's bend ``kappa(s)``; the car turns at ``Omega = kappa * v``.
    The cabin hangs at its rest angle (perpendicular to the track: on a frictionless track the
    felt force is the track's normal force) and ``psi`` is how far it has swung off that rest.
    Damping acts relative to the car (pivot friction), so:

        psi'' + 2 zeta omega psi' + omega^2 psi = -dOmega/dt

    Steady turning, steady climbing, a straight line of any slope: ``dOmega/dt = 0``, the cabin
    is still. Only a *change* in how the car turns kicks it, and then it rings and dies out.
    Written as ``chi = psi' + Omega`` (the cabin's own turn rate) so no third derivative of
    the string is needed:  ``psi' = chi - Omega``,  ``chi' = -2 zeta omega (chi - Omega) -
    omega^2 psi``.

    Returns ``(psi, psi_dot / omega, energy, envelope)`` with
    ``energy = psi_dot^2 + omega^2 psi^2`` (kinetic + restoring, per unit inertia; units
    1 / ride-time^2, g = 1). ``envelope`` is what you'd *hear*: the energy with instant attack
    and a release no faster than the cabin's own free ring-down ``exp(-2 zeta omega t)``. "that
    wobble keeps going until it calms down" - a cabin that was kicked stays loud for its own
    decay time even if the forcing happens to cancel its swing early (e.g. right at a bend's
    apex, where the turn rate peaks and stops changing). Same idea as an audio envelope
    follower whose release is set by the instrument, not by a knob.
    """
    n = s.size
    psi_out = np.zeros(n, dtype=np.float64)
    rate_out = np.zeros(n, dtype=np.float64)
    energy = np.zeros(n, dtype=np.float64)
    envelope = np.zeros(n, dtype=np.float64)
    if n < 2 or omega <= 0.0:
        return psi_out, rate_out, energy, envelope
    v = np.ones(n, dtype=np.float64) if speed is None else np.asarray(speed, dtype=np.float64)
    big_omega = np.asarray(turn_rate_s, dtype=np.float64) * v

    w2 = omega * omega
    two_zw = 2.0 * _CABIN_DAMPING * omega
    psi, chi = 0.0, float(big_omega[0])  # at rest relative to the car at the start

    def f(ps: float, ch: float, om: float) -> tuple[float, float]:
        rel = ch - om
        return rel, -two_zw * rel - w2 * ps

    for i in range(n - 1):
        ds_tot = float(s[i + 1] - s[i])
        if ds_tot <= 0.0:
            psi_out[i + 1], rate_out[i + 1], energy[i + 1] = psi_out[i], rate_out[i], energy[i]
            envelope[i + 1] = envelope[i]
            continue
        # Ride time for this step: dt = ds / v (trapezoid in 1 / v).
        dt_tot = 0.5 * ds_tot * (1.0 / float(v[i]) + 1.0 / float(v[i + 1]))
        n_sub = max(1, int(math.ceil(omega * dt_tot / 0.1)))
        h = dt_tot / n_sub
        o0 = float(big_omega[i])
        do = (float(big_omega[i + 1]) - o0) / n_sub
        for j in range(n_sub):
            oa, om_, ob = o0 + j * do, o0 + (j + 0.5) * do, o0 + (j + 1.0) * do
            k1p, k1c = f(psi, chi, oa)
            k2p, k2c = f(psi + 0.5 * h * k1p, chi + 0.5 * h * k1c, om_)
            k3p, k3c = f(psi + 0.5 * h * k2p, chi + 0.5 * h * k2c, om_)
            k4p, k4c = f(psi + h * k3p, chi + h * k3c, ob)
            psi += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            chi += (h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c)
        psi_dot = chi - float(big_omega[i + 1])
        psi_out[i + 1] = psi
        rate_out[i + 1] = psi_dot / omega
        energy[i + 1] = psi_dot * psi_dot + w2 * psi * psi
        envelope[i + 1] = max(energy[i + 1], envelope[i] * math.exp(-two_zw * dt_tot))

    return psi_out, rate_out, energy, envelope


_E = math.e


def _cabin_omega_geom(bend: FloatArray, total_len: float) -> float:
    """Cabin frequency from the string's geometry: one cycle per tightest bend radius.

    ``omega = 2 pi max|bend|`` (crest speed 1): the cabin's period is the time to travel the
    radius of the sharpest bend the string has. Pin count does not enter, only the shape.
    (First version used one cycle per control-polygon leg. That made the cabin hear every
    knot - knots sit on pins - so the strip stuttered and changed with the number of dots.)
    """
    k = float(np.max(np.abs(bend))) if bend.size else 0.0
    if not np.isfinite(k) or k <= 1e-12:
        return 2.0 * math.pi / max(total_len, 1e-12)
    return 2.0 * math.pi * k


def _ring_smooth(t: FloatArray, x: FloatArray, rate: float) -> FloatArray:
    """Zero-phase exponential smoothing in ride time at the cabin's own energy decay rate.

    A forward pass then a backward pass of ``y' = rate * (x - y)``. The time constant is the
    cabin's ring-down (``1 / (2 zeta omega)``), so this adds no knob: it blurs exactly over
    "how long one kick keeps ringing". What it removes is the knot-to-knot stutter (each spline
    knot - a pin position - nudges the cabin); what it keeps is the swell of a bend, like a
    bending-moment diagram being the smooth integral of the load.
    """
    n = x.size
    if n < 2 or rate <= 0.0:
        return x.copy()
    a = np.exp(-rate * np.diff(t))
    y = np.empty(n, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, n):
        y[i] = a[i - 1] * y[i - 1] + (1.0 - a[i - 1]) * x[i]
    z = np.empty(n, dtype=np.float64)
    z[-1] = y[-1]
    for i in range(n - 2, -1, -1):
        z[i] = a[i] * z[i + 1] + (1.0 - a[i]) * y[i]
    return z


def heat_bursts(
    s: FloatArray, width: FloatArray, omega: float = _CABIN_OMEGA
) -> tuple[tuple[float, float], ...]:
    """Where the stroke is thick: one interval per heat burst, sized by the cabin's own decay.

    No threshold is typed in. The only scale is the cabin's decrement: its swing amplitude
    falls by a factor ``e`` per ring (``_CABIN_DECREMENT = 1``). So

    * a burst is a peak of the stroke width that stands at least ``e`` times above the
      valley that separates it from its higher neighbour (it rings above what's around it;
      smaller bumps merge into their neighbour, like topological persistence);
    * the burst extends from its peak outward until the width has decayed by ``e`` (one
      ring of the cabin) or until it reaches the valley to the next burst, whichever is
      first. So the box size comes from how long the cars keep feeling it.

    A width that is zero to float64 resolution everywhere (a straight line) has no bursts.
    """
    w = np.asarray(width, dtype=np.float64)
    n = w.size
    if n < 3:
        return ()
    w_max = float(np.max(w))
    floor = math.sqrt(float(np.finfo(np.float64).eps)) * omega
    if w_max <= floor:
        return ()

    # Local maxima (plateau-safe: take the first index of a flat top), endpoints included.
    up = np.concatenate([[True], w[1:] > w[:-1]])
    down = np.concatenate([w[:-1] >= w[1:], [True]])
    peaks = [int(i) for i in np.flatnonzero(up & down)]
    if not peaks:
        peaks = [int(np.argmax(w))]

    def valley(a: int, b: int) -> int:
        return a + int(np.argmin(w[a : b + 1]))

    # Persistence-style merge: drop the weakest peak whose rise above its key valley is < e.
    while len(peaks) > 1:
        worst, worst_ratio = -1, math.inf
        for k, p in enumerate(peaks):
            vals = []
            if k > 0:
                vals.append(w[valley(peaks[k - 1], p)])
            if k < len(peaks) - 1:
                vals.append(w[valley(p, peaks[k + 1])])
            key = max(max(vals), floor)
            ratio = w[p] / key
            if ratio < worst_ratio:
                worst, worst_ratio = k, ratio
        if worst_ratio >= _E:
            break
        # Merge: the dropped peak's basin joins its higher neighbour.
        peaks.pop(worst)

    out: list[tuple[float, float]] = []
    for k, p in enumerate(peaks):
        lo_lim = valley(peaks[k - 1], p) if k > 0 else 0
        hi_lim = valley(p, peaks[k + 1]) if k < len(peaks) - 1 else n - 1
        if w[p] <= floor:
            continue
        cut = w[p] / _E
        i = p
        while i > lo_lim and w[i - 1] >= cut:
            i -= 1
        j = p
        while j < hi_lim and w[j + 1] >= cut:
            j += 1
        a, b = float(s[i]), float(s[j])
        if b > a:
            out.append((a, b))
    return tuple(out)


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
    # Cabin energy |dp/dt|^2 + omega^2 |p - T|^2 of the gondola riding forward / backward.
    cabin_energy: FloatArray | None = None
    cabin_energy_back: FloatArray | None = None
    # Heat: how much the ride is *changing* here. Stroke width = sqrt(heat).
    heat: FloatArray | None = None

    @property
    def progress(self) -> FloatArray:
        """Normalized pulled-taut arc-length coordinate ``s / L`` in ``[0, 1]``."""
        total = float(self.distance[-1]) if self.distance.size > 0 else 0.0
        if total <= 1e-12:
            return np.zeros_like(self.distance)
        return self.distance / total

    @property
    def stroke_width(self) -> FloatArray:
        """Stroke width on the pulled-taut string = the heat, as an amplitude (sqrt(heat)).

        Owner, 2026-12-09: "we have no "heat", we have our geometry variables, acceleration,
        whatnot - that's our "heat", and the stroke widths are basically the "heatmap". they
        refer to the same thing."
        """
        if self.heat is None:
            return self.ruler
        return np.sqrt(self.heat)

    @property
    def swing(self) -> FloatArray:
        """Combined 2-axis gondola cabin deflection magnitude hypot(swing_x, swing_y)."""
        return np.hypot(self.swing_x, self.swing_y)

    def hot_segments(self) -> tuple[tuple[float, float], ...]:
        """Arc-length intervals of the heat bursts (see ``heat_bursts``)."""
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
    # swing_x = cabin angle off its rest, swing_y = its angular rate / omega (phase plane).
    omega = _cabin_omega_geom(bend, total_len)
    swing_x, swing_y, cabin_energy, env_fwd = _gondola(s_eval, bend, coaster_speed, omega)
    # Same gondola, same string, driven the other way. Not a second path: one string, ridden
    # in both directions, so a bend's ring shows up on both of its flanks (the original pitch's
    # "run forward + backward", and "each feature keeps its flanks"). Reversing the direction
    # flips the sign of the bend.
    _, _, back_rev, env_back_rev = _gondola(
        total_len - s_eval[::-1], -bend[::-1], coaster_speed[::-1], omega
    )
    cabin_energy_back = back_rev[::-1].copy()
    env_back = env_back_rev[::-1].copy()

    # Heat = how hard the ride is *changing*: the cabin's wobble loudness, ridden both ways.
    # The cabin only moves when the turn rate changes, then rings and dies out, so a steady
    # climb, a steady bend or a straight line are cold and a bend lights up with its flanks.
    # The jerk channels are kept as Ride channels for the learned reader, but not summed in:
    # jerk_norm carries d(bend)/ds, which on a cubic spline jumps at every knot (knot = pin
    # position, i.e. the dots leaking back in); the cabin integrates the same information
    # smoothly. Units: 1 / ride-time^2, g = 1.
    heat = _ring_smooth(
        clock, cabin_energy + cabin_energy_back, 2.0 * _CABIN_DAMPING * omega
    )
    hot_s = heat_bursts(s_eval, np.sqrt(heat), omega)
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
        hot=hot_s,
        clock=clock,
        jerk_tan=jerk_tan,
        jerk_norm=jerk_norm,
        cabin_energy=cabin_energy,
        cabin_energy_back=cabin_energy_back,
        heat=heat,
    )
