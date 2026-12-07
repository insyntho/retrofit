"""Grid-free physical Tracer: ride the continuous cubic B-spline with Rollercoaster + Gondola.

The path is the builder's exact C^2 cubic B-spline ``(x(q), y(q))`` in the Talbot-banked arena,
so position, heading, bend and d(bend)/dq are evaluated analytically at any parameter ``q``.
Two independent cars ride the string in parallel with zero free constants:

* **Top / Rollercoaster** (gravity along -Y, exact analytic energy conservation):
  ``v_c^2 = 1 + 2 * (y_max - y)`` (speed 1 at the highest crest, faster in valleys), reading
  ``coaster_speed`` = v_c, ``coaster_tan`` = -sin(heading), and
  ``coaster_norm`` = cos(heading) + v_c^2 * bend (felt G-force: dips on crests, spikes in valleys).
* **Bottom / Gondola** (constant unit speed v_g = 1 along arc length s):
  2-axis linear Butterworth cabin (damping 1/sqrt(2), natural frequency 2*pi = 1 cycle per arena
  unit) driven directly by the string tangent T(s) = (cos(heading), sin(heading)).
  Solving ``p'' + 2*zeta*omega*p' + omega^2*(p - T) = 0`` with ``p(0) = T(0), p'(0) = 0`` gives
  ``swing_x = -p_x'`` and ``swing_y = -p_y'``, which satisfy
  ``phi'' + 2*zeta*omega*phi' + omega^2*(phi + a(s)) = 0`` for ``a(s) = dT/ds`` without ever
  differentiating noisy endpoint curvature.
* **Ruler strip**: 0th-derivative orthogonal Total-Least-Squares deviation above the unit-arena
  45-degree arch cut; its edges are added to the integrator's breakpoints so a breadcrumb lands
  on every feature edge.

Numerics:

* Bogacki-Shampine 3(2) embedded pair (``scipy.integrate.RK23``) with explicit Gustafsson step
  control (Gustafsson 1991, ACM TOMS; constants from Fekete, Conde & Shadid, arXiv:1806.08693,
  sec. 3.1). Spline knots and ruler edges are landed on exactly so steps never straddle kinks.
"""

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, PPoly

from retrofit.types import FloatArray

# Units: arena unit = 1, crest speed = 1, gravity = 1.
_CRUISE = 1.0
# Cabin: maximally flat (Butterworth) damping; 1 cycle per arena unit (omega = 2*pi).
_CABIN_DAMPING = 1.0 / math.sqrt(2.0)
_CABIN_OMEGA = 2.0 * math.pi
# Ruler geometry (no free constants):
# - A straight line has m = 2 parameters -> m + 1 = 3 Chebyshev alternation spans (L / 3),
#   giving minimum ruler foot W_foot = L / 6 (half an alternation span).
# - Across the 45-degree diagonal sqrt(2) of the unit-area arena, a symmetric 45-degree (pi/4)
#   arch has curvature kappa_arch = (pi / 4) / sqrt(2); its exact orthogonal RMS line-fit
#   residual (2nd Legendre polynomial P_2 norm) over span W is kappa_arch * W^2 / (12 * sqrt(5)).
_CHEBYSHEV_FOOT_DIV = 6.0
_ARCH_BEND = (math.pi / 4.0) / math.sqrt(2.0)
_LEGENDRE_P2_DIV = 12.0 * math.sqrt(5.0)
_RULER_BINS = 256

# Bogacki-Shampine 3(2), as in scipy.integrate.RK23.
_BS_C = (0.0, 0.5, 0.75)
_BS_B = (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0)
_BS_E = (5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0)
_ERR_ORDER = 3.0  # embedded estimate is second order, so its local error is O(h^3)

# Explicit Gustafsson controller (arXiv:1806.08693, eqs. 19 and 23).
_K1 = 0.367
_K2 = 0.268
_FAC = 0.9
_FAC_MIN = 0.1
_FAC_MAX = 5.0
_ERR_FLOOR = 1e-10

DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-6


def _horner(c: tuple[float, ...], d: float) -> float:
    """Evaluate descending-power polynomial tuple ``c`` at ``d`` without NumPy dispatch overhead."""
    n = len(c)
    if n == 4:
        return ((c[0] * d + c[1]) * d + c[2]) * d + c[3]
    if n == 3:
        return (c[0] * d + c[1]) * d + c[2]
    if n == 2:
        return c[0] * d + c[1]
    if n == 1:
        return c[0]
    acc = 0.0
    for v in c:
        acc = acc * d + v
    return acc


def ruler_profile_on_grid(
    xg: FloatArray, yg: FloatArray
) -> tuple[FloatArray, float, float]:
    """0th-derivative orthogonal Total-Least-Squares (Pearson 1901) ruler profile on uniform s-grid.

    Given ``M + 1`` points ``(xg, yg)`` spaced uniformly by arc length along ``[0, L]``, returns
    ``(R, cut, w_foot_len)`` at the ``M`` bin midpoints:
    * ``e_left(s)``: monotone orthogonal RMS residual of a straight ruler pushed in from ``s = 0``;
    * ``e_right(s)``: monotone orthogonal RMS residual of a straight ruler pushed in from ``s = L``;
    * ``e_hinge(s)``: orthogonal RMS residual of a local ruler of length ``W_foot`` straddling ``s``
      (catches C^0 hinges between two straight arms such as a delayed ramp);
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


class ExactPath:
    """Exact geometry of a parametric B-spline path (x(q), y(q)), q in [0, 1]."""

    def __init__(self, spl_tau: BSpline, spl_u: BSpline) -> None:
        self._x = spl_tau
        self._y = spl_u
        pp_x = PPoly.from_spline(spl_tau)
        pp_y = PPoly.from_spline(spl_u)
        edges = pp_x.x
        real = np.flatnonzero(np.diff(edges) > 0.0)
        self._lo = edges[real]
        self._hi = edges[real + 1]
        self._lo_list = [float(v) for v in self._lo]
        self._n_spans = len(self._lo_list)
        self.knots = np.concatenate([self._lo, self._hi[-1:]])
        self._deg = int(spl_tau.k)
        self._cx = [[np.asarray(pp_x.c[:, i])] for i in real]
        self._cy = [[np.asarray(pp_y.c[:, i])] for i in real]
        for cx, cy in zip(self._cx, self._cy, strict=True):
            for _ in range(3):
                cx.append(np.polyder(cx[-1]) if cx[-1].size > 1 else np.zeros(1))
                cy.append(np.polyder(cy[-1]) if cy[-1].size > 1 else np.zeros(1))
        self._tx = [tuple(tuple(float(v) for v in c) for c in cx) for cx in self._cx]
        self._ty = [tuple(tuple(float(v) for v in c) for c in cy) for cy in self._cy]

    def span(self, q: float, *, forward: bool = True) -> int:
        """Index of the piece a ride at q is on: the one ahead in the riding direction."""
        i = (bisect_right(self._lo_list, q) if forward else bisect_left(self._lo_list, q)) - 1
        if i < 0:
            return 0
        if i >= self._n_spans:
            return self._n_spans - 1
        return i

    def point(self, q: float) -> tuple[float, float]:
        i = self.span(q)
        d = q - self._lo_list[i]
        return _horner(self._tx[i][0], d), _horner(self._ty[i][0], d)

    def y_max(self) -> float:
        """Exact global maximum of y(q) over q in [0, 1] across all polynomial pieces."""
        best = max(self.point(0.0)[1], self.point(1.0)[1])
        for i in range(self._n_spans):
            width = float(self._hi[i] - self._lo[i])
            cy0 = self._ty[i][0]
            best = max(best, _horner(cy0, 0.0), _horner(cy0, width))
            dy_c = self._cy[i][1]
            if dy_c.size > 1:
                for r in np.roots(dy_c):
                    if abs(r.imag) <= 1e-12 * width and 0.0 < r.real < width:
                        best = max(best, _horner(cy0, float(r.real)))
        return float(best)

    def local(self, q: float, span: int | None = None) -> tuple[float, float, float, float]:
        """Return (m = ds/dq, heading, bend, d(bend)/dq) at q on piece ``span``."""
        i = self.span(q) if span is None else span
        d = q - self._lo_list[i]
        tx, ty = self._tx[i], self._ty[i]
        x1, y1 = _horner(tx[1], d), _horner(ty[1], d)
        x2, y2 = _horner(tx[2], d), _horner(ty[2], d)
        x3, y3 = _horner(tx[3], d), _horner(ty[3], d)
        m = math.hypot(x1, y1)
        num = x1 * y2 - y1 * x2
        m2 = m * m
        kappa = num / (m2 * m)
        dnum = x1 * y3 - y1 * x3
        dm = (x1 * x2 + y1 * y2) / m
        dkappa = (dnum * m - 3.0 * num * dm) / (m2 * m2)
        return m, math.atan2(y1, x1), kappa, dkappa

    def breakpoints(self) -> FloatArray:
        """Interior knots sorted inside (0, 1) where the cubic spline changes polynomial piece."""
        return np.unique(np.asarray(self.knots[1:-1], dtype=np.float64))

    def ruler_analysis(
        self, n_bins: int = _RULER_BINS
    ) -> tuple[FloatArray, FloatArray, float, tuple[tuple[float, float], ...]]:
        """Evaluate the 0th-derivative orthogonal TLS ruler on ``ExactPath``.

        Returns ``(q_mid, prof, cut, q_intervals)``, independent of ODE stepper tolerances so
        both coarse and fine rides land breadcrumbs on identical feature edges in ``q``.
        """
        q_fine = np.linspace(0.0, 1.0, 4 * n_bins + 1, dtype=np.float64)
        xf = np.asarray(self._x(q_fine), dtype=np.float64)
        yf = np.asarray(self._y(q_fine), dtype=np.float64)
        sf = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xf), np.diff(yf)))])
        total_len = float(sf[-1])
        if total_len <= 1e-12:
            return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64), 0.0, ()

        sg = np.linspace(0.0, total_len, n_bins + 1, dtype=np.float64)
        xg = np.interp(sg, sf, xf)
        yg = np.interp(sg, sf, yf)
        prof, cut, _ = ruler_profile_on_grid(xg, yg)
        s_mid = 0.5 * (sg[:-1] + sg[1:])
        q_mid = np.interp(s_mid, sf, q_fine)

        v = prof - cut
        if not np.any(v > 0.0):
            return q_mid, prof, cut, ()

        s_runs: list[tuple[float, float]] = []
        start: float | None = 0.0 if v[0] > 0.0 else None
        for i in range(v.size - 1):
            a, b = float(v[i]), float(v[i + 1])
            if (a > 0.0) != (b > 0.0):
                s_cross = float(s_mid[i] + (a / (a - b)) * (s_mid[i + 1] - s_mid[i]))
                if b > 0.0:
                    start = s_cross
                elif start is not None:
                    s_runs.append((start, s_cross))
                    start = None
        if start is not None:
            s_runs.append((start, total_len))

        q_intervals: list[tuple[float, float]] = []
        for sa, sb in s_runs:
            qa = 0.0 if sa <= 0.0 else float(np.clip(np.interp(sa, sf, q_fine), 0.0, 1.0))
            qb = 1.0 if sb >= total_len else float(np.clip(np.interp(sb, sf, q_fine), 0.0, 1.0))
            if qb > qa + 1e-12:
                q_intervals.append((qa, qb))
        return q_mid, prof, cut, tuple(q_intervals)


@dataclass(frozen=True, slots=True)
class _Steps:
    x: FloatArray
    y: FloatArray
    slope_in: FloatArray
    slope_out: FloatArray
    rejected: int
    _x_list: tuple[float, ...] = ()

    def interval(self, x: float) -> int:
        """Index i of the step [x_i, x_i+1] that contains x."""
        xl = self._x_list
        n = len(xl)
        i = bisect_right(xl, x) - 1
        if i < 0:
            return 0
        if i >= n - 2:
            return n - 2
        return i

    def dense(self, x: float, j: int) -> float:
        """Component j at x from the cubic Hermite through each step's end values and slopes."""
        i = self.interval(x)
        x0, x1 = self._x_list[i], self._x_list[i + 1]
        h = x1 - x0
        t = (x - x0) / h if h > 0.0 else 0.0
        y0, y1 = float(self.y[i, j]), float(self.y[i + 1, j])
        d0, d1 = float(self.slope_out[i, j]) * h, float(self.slope_in[i + 1, j]) * h
        t2 = t * t
        t3 = t2 * t
        return (
            (2.0 * t3 - 3.0 * t2 + 1.0) * y0
            + (t3 - 2.0 * t2 + t) * d0
            + (-2.0 * t3 + 3.0 * t2) * y1
            + (t3 - t2) * d1
        )


Field = Callable[[float, FloatArray, int], FloatArray]


def _start_step(
    f: Field,
    span_id: int,
    x0: float,
    y: FloatArray,
    k1: FloatArray,
    span: float,
    rtol: float,
    atol: float,
) -> float:
    """Starting step: Hairer, Norsett & Wanner I, p. 169 (as cited in arXiv:1806.08693)."""
    sign = math.copysign(1.0, span)
    span = abs(span)
    sc0 = atol + np.abs(y) * rtol
    d0 = float(np.max(np.abs(y) / sc0))
    d1 = float(np.max(np.abs(k1) / sc0))
    h0 = min(1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1, span)
    d2 = float(np.max(np.abs(f(x0 + sign * h0, y + sign * h0 * k1, span_id) - k1) / sc0)) / h0
    big = max(d1, d2)
    h1 = max(1e-6, h0 * 1e-3) if big <= 1e-15 else (0.01 / big) ** (1.0 / _ERR_ORDER)
    return min(100.0 * h0, h1, span)


def _bs23(
    f: Field, span_id: int, x: float, y: FloatArray, ka: FloatArray, h: float, x_new: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One Bogacki-Shampine step on one spline piece: (y_new, slope at end, embedded error)."""
    kb = f(x + _BS_C[1] * h, y + h * 0.5 * ka, span_id)
    kc = f(x + _BS_C[2] * h, y + h * 0.75 * kb, span_id)
    y_new = y + h * (_BS_B[0] * ka + _BS_B[1] * kb + _BS_B[2] * kc)
    kd = f(x_new, y_new, span_id)
    err_vec = h * (_BS_E[0] * ka + _BS_E[1] * kb + _BS_E[2] * kc + _BS_E[3] * kd)
    return y_new, kd, err_vec


def _ride_adaptive(
    f: Field,
    y0: FloatArray,
    x0: float,
    x1: float,
    *,
    pick_span: Callable[[float], int],
    breaks: FloatArray,
    rtol: float,
    atol: float,
    max_steps: int = 200_000,
) -> _Steps:
    """Integrate smooth piecewise ODE y' = f(x, y, span) with BS3(2) + Gustafsson step control."""
    span = x1 - x0
    d = math.copysign(1.0, span)
    tiny = 1e-12 * abs(span)
    inside = [float(v) for v in breaks if min(x0, x1) + tiny < v < max(x0, x1) - tiny]
    stops = sorted(inside, key=lambda v: d * v) + [x1]
    y = np.asarray(y0, dtype=np.float64)
    span_id = pick_span(x0)
    k1 = f(x0, y, span_id)
    h = _start_step(f, span_id, x0, y, k1, span, rtol, atol)

    xs, ys, s_in, s_out = [x0], [y.copy()], [k1.copy()], [k1.copy()]
    x = x0
    rejected = 0
    for stop in stops:
        err_prev: float | None = None
        just_rejected = False
        while d * (stop - x) > 0.0:
            if len(xs) > max_steps:
                raise RuntimeError("Tracer ride exceeded the step budget")
            landing = h >= d * (stop - x) - tiny
            x_new = stop if landing else x + d * h
            h_try = d * (x_new - x)
            y_new, kd, err_vec = _bs23(f, span_id, x, y, k1, d * h_try, x_new)
            sc = atol + np.maximum(np.abs(y), np.abs(y_new)) * rtol
            err = float(np.max(np.abs(err_vec) / sc))
            if not math.isfinite(err):
                raise RuntimeError("Tracer ride produced a non-finite state")
            err = max(err, _ERR_FLOOR)
            if err_prev is None:
                beta = err ** (-1.0 / _ERR_ORDER)
            else:
                beta = err ** (-_K1 / _ERR_ORDER) * (err_prev / err) ** (_K2 / _ERR_ORDER)
            fac_max = _FAC if just_rejected else _FAC_MAX
            h_next = h_try * min(fac_max, max(_FAC_MIN, _FAC * beta))

            if err <= 1.0 or h_try <= 2.0 * tiny:
                x = x_new
                y = y_new
                xs.append(x)
                ys.append(y.copy())
                s_in.append(kd.copy())
                h = h if landing else h_next
                just_rejected = False
                if x == stop:
                    span_id = pick_span(x)
                    k1 = f(x, y, span_id)
                    err_prev = None
                else:
                    k1 = kd
                    err_prev = err
                s_out.append(k1.copy())
            else:
                rejected += 1
                just_rejected = True
                h = max(h_next, tiny)
    x_arr, y_arr = np.asarray(xs), np.asarray(ys)
    sin_arr, sout_arr = np.asarray(s_in), np.asarray(s_out)
    if d < 0.0:
        x_arr, y_arr = x_arr[::-1], y_arr[::-1]
        sin_arr, sout_arr = sout_arr[::-1], sin_arr[::-1]
    return _Steps(
        x=x_arr,
        y=y_arr,
        slope_in=sin_arr,
        slope_out=sout_arr,
        rejected=rejected,
        _x_list=tuple(float(v) for v in x_arr),
    )


@dataclass(frozen=True, slots=True)
class Ride:
    """Breadcrumbs of one Tracer ride: independent Rollercoaster + Gondola + Ruler on the string."""

    param: FloatArray
    distance: FloatArray
    time: FloatArray
    height: FloatArray
    heading: FloatArray
    bend: FloatArray
    # Top / Rollercoaster (exact analytic energy conservation, g=1, v_top=1)
    coaster_speed: FloatArray
    coaster_tan: FloatArray
    coaster_norm: FloatArray
    # Bottom / Gondola (constant unit speed v_g=1, 2-axis Butterworth cabin omega=2*pi)
    swing_x: FloatArray
    swing_y: FloatArray
    ruler: FloatArray
    hot: tuple[tuple[float, float], ...]
    rejected_steps: int
    rtol: float
    atol: float

    @property
    def swing(self) -> FloatArray:
        """Combined 2-axis gondola cabin deflection magnitude hypot(swing_x, swing_y)."""
        return np.hypot(self.swing_x, self.swing_y)

    def hot_segments(self) -> tuple[tuple[float, float], ...]:
        """Stretches of the straightened string where a straight ruler fails to fit (the 0th-
        derivative orthogonal TLS ruler exceeds the unit-arena arch cut), as (distance start,
        distance end). Breadcrumbs land on every edge, so coarse and fine rides agree."""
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
    path: ExactPath,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Ride:
    """Ride the exact path with two independent parallel cars: Rollercoaster and Gondola."""
    q_mid_ruler, prof_ruler, _, q_ruler_intervals = path.ruler_analysis()
    ruler_breaks = np.asarray(
        [q for pair in q_ruler_intervals for q in pair if 0.0 < q < 1.0],
        dtype=np.float64,
    )
    breaks = np.unique(np.concatenate([path.breakpoints(), ruler_breaks]))
    y_max = path.y_max()

    two_zeta_omega = 2.0 * _CABIN_DAMPING * _CABIN_OMEGA
    omega2 = _CABIN_OMEGA * _CABIN_OMEGA

    # State: [distance, px, qx, py, qy] advancing along arc length ds = m * dq at constant v_g = 1.
    # swing_x = -qx and swing_y = -qy solve phi'' + 2*zeta*omega*phi' + omega^2*(phi + a(s)) = 0.
    def f_gondola(q: float, y: FloatArray, span_id: int) -> FloatArray:
        m, theta, _, _ = path.local(q, span_id)
        tx = math.cos(theta)
        ty = math.sin(theta)
        px, qx, py, qy = float(y[1]), float(y[2]), float(y[3]), float(y[4])
        return np.array(
            [
                m,
                qx * m,
                (-omega2 * (px - tx) - two_zeta_omega * qx) * m,
                qy * m,
                (-omega2 * (py - ty) - two_zeta_omega * qy) * m,
            ]
        )

    _, theta0, _, _ = path.local(0.0, path.span(0.0))
    y_init = np.array([0.0, math.cos(theta0), 0.0, math.sin(theta0), 0.0])
    fwd = _ride_adaptive(
        f_gondola,
        y_init,
        0.0,
        1.0,
        pick_span=path.span,
        breaks=breaks,
        rtol=rtol,
        atol=atol,
    )

    n = fwd.x.size
    cols = np.empty((n, 7))
    for i, qq in enumerate(fwd.x):
        qf = float(qq)
        x_pt, y_pt = path.point(qf)
        _, theta, kappa, _ = path.local(qf, path.span(qf))
        v_c2 = _CRUISE * _CRUISE + 2.0 * max(0.0, y_max - y_pt)
        c_speed = math.sqrt(v_c2)
        c_tan = -math.sin(theta)
        c_norm = math.cos(theta) + v_c2 * kappa
        cols[i] = (x_pt, y_pt, theta, kappa, c_speed, c_tan, c_norm)

    distance = fwd.y[:, 0]
    ruler = (
        np.interp(fwd.x, q_mid_ruler, prof_ruler)
        if q_mid_ruler.size > 1
        else np.zeros(n, dtype=np.float64)
    )

    hot: list[tuple[float, float]] = []
    for qa, qb in q_ruler_intervals:
        ia = 0 if qa <= 0.0 else int(np.argmin(np.abs(fwd.x - qa)))
        ib = (n - 1) if qb >= 1.0 else int(np.argmin(np.abs(fwd.x - qb)))
        a, b = float(distance[ia]), float(distance[ib])
        if b > a:
            if hot and hot[-1][1] >= a:
                hot[-1] = (hot[-1][0], max(hot[-1][1], b))
            else:
                hot.append((a, b))

    return Ride(
        param=fwd.x,
        distance=distance,
        time=cols[:, 0],
        height=cols[:, 1],
        heading=np.unwrap(cols[:, 2]),
        bend=cols[:, 3],
        coaster_speed=cols[:, 4],
        coaster_tan=cols[:, 5],
        coaster_norm=cols[:, 6],
        swing_x=-fwd.y[:, 2],
        swing_y=-fwd.y[:, 4],
        ruler=ruler,
        hot=tuple(hot),
        rejected_steps=fwd.rejected,
        rtol=rtol,
        atol=atol,
    )
