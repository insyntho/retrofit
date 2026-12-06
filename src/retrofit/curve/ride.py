"""Grid-free physical Tracer: ride the continuous path with adaptive Gustafsson step control.

The path is the builder's exact B-spline (tau(q), u(q)) in the normalized arena, so position,
heading, bend and the bend's rate are evaluated exactly at any parameter value. Nothing is
sampled on a fixed grid. The Tracer rides it with an embedded Runge-Kutta pair and the
explicit Gustafsson step-size controller; the steps it accepts are the breadcrumbs, and their
density is the heat (short steps where the ride changes fast, long steps on calm road). The hot
strip is the corners: where |bend| > 1, grip caps the speed below cruise. Its edges are the
exact |bend| = 1 crossings (polynomial roots), which the ride lands on like knots.

Physics (docs/training_design_notes.md sections 5-6):

* Units: the arena unit is the only length and speed is in cruise units, so the grip budget is
  1 and every load is a fraction of grip.
* Speed: friction circle, a_T^2 + a_N^2 <= 1 with a_N = v^2 kappa. A bend wider than the arena
  unit is taken at full speed; v^2 <= 1/|kappa| on sharper ones. A backward sweep brakes
  before bends, the forward ride accelerates out of them, and the ride takes the slower one.
* Views (the drawn curve lies in X-Y, each view is it rotated 90 degrees in space):
  front / train (gravity along Z) reads ``braking`` = a_T and ``side_force`` = a_N;
  top / roller coaster adds no separate channel (cos(heading) plus mu times a_N);
  bottom / cable car hangs a linear cabin from the carriage, with damping 1/sqrt(2) and natural
  frequency equal to the heading rate of a one-unit bend at cruise. ``swing`` is the cabin's
  angle (grip units), driven by the carriage's horizontal acceleration a_x.

Numerics:

* Bogacki-Shampine 3(2) embedded pair, coefficients as in ``scipy.integrate.RK23``.
* Explicit Gustafsson controller (Gustafsson 1991, ACM TOMS), constants k1 = 0.367,
  k2 = 0.268, safety 0.9, step ratio limited to [0.1, 5] (0.9 right after a rejection), and an
  error floor of 1e-10; all as given in Fekete, Conde & Shadid, arXiv:1806.08693, sec. 3.1.
* Error per step is the max-norm of the embedded difference scaled by
  atol + max(|y_n|, |y_n+1|) * rtol. The tolerance sets how many breadcrumbs there are, not
  the physics.
* Places where the right-hand side is not smooth are landed on and the method restarts there
  (fresh slope, fresh controller memory), so the error estimate never straddles a kink:
  the spline's knots and bend extrema are found in advance; switches of the ride (reaching the
  speed cap, the cap changing from cruise to a corner limit, accelerating changing to braking)
  are located on the fly by bisection on the step (event location).
* Between breadcrumbs each pass is read from the stepper's own cubic Hermite dense output.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, PPoly

from retrofit.types import FloatArray

# Units: arena unit = 1, cruise = 1, so grip = cruise^2 / arena unit = 1.
_GRIP = 1.0
_CRUISE = 1.0
# Cabin: maximally flat (Butterworth) damping; natural frequency of a one-unit bend at cruise.
_CABIN_DAMPING = 1.0 / math.sqrt(2.0)
_CABIN_OMEGA = 1.0
# A bend is a corner (the hot strip) where grip caps the speed below cruise: v^2 <= grip/|bend|
# drops under cruise^2 once |bend| > grip / cruise^2, a radius smaller than the arena unit.
_CORNER_BEND = _GRIP / (_CRUISE * _CRUISE)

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


class ExactPath:
    """Exact geometry of a parametric B-spline path (tau(q), u(q)), q in [0, 1].

    Each knot span is one polynomial piece. ``local`` can evaluate a named piece anywhere,
    which gives one-sided limits at knots (a step that ends on a knot uses the piece it rode).
    """

    def __init__(self, spl_tau: BSpline, spl_u: BSpline) -> None:
        self._x = spl_tau
        self._y = spl_u
        pp_x = PPoly.from_spline(spl_tau)
        pp_y = PPoly.from_spline(spl_u)
        edges = pp_x.x
        real = np.flatnonzero(np.diff(edges) > 0.0)
        self._lo = edges[real]
        self._hi = edges[real + 1]
        self.knots = np.concatenate([self._lo, self._hi[-1:]])
        self._deg = int(spl_tau.k)
        self._cx = [[np.asarray(pp_x.c[:, i])] for i in real]
        self._cy = [[np.asarray(pp_y.c[:, i])] for i in real]
        for cx, cy in zip(self._cx, self._cy, strict=True):
            for _ in range(3):
                cx.append(np.polyder(cx[-1]) if cx[-1].size > 1 else np.zeros(1))
                cy.append(np.polyder(cy[-1]) if cy[-1].size > 1 else np.zeros(1))

    def span(self, q: float, *, forward: bool = True) -> int:
        """Index of the piece a ride at q is on: the one ahead in the riding direction."""
        side = "right" if forward else "left"
        i = int(np.searchsorted(self._lo, q, side=side)) - 1
        return int(np.clip(i, 0, self._lo.size - 1))

    def point(self, q: float) -> tuple[float, float]:
        return float(self._x(q)), float(self._y(q))

    def local(self, q: float, span: int | None = None) -> tuple[float, float, float, float]:
        """Return (m = ds/dq, heading, bend, d(bend)/dq) at q on piece ``span``."""
        i = self.span(q) if span is None else span
        d = q - float(self._lo[i])
        cx, cy = self._cx[i], self._cy[i]
        x1, y1 = float(np.polyval(cx[1], d)), float(np.polyval(cy[1], d))
        x2, y2 = float(np.polyval(cx[2], d)), float(np.polyval(cy[2], d))
        x3, y3 = float(np.polyval(cx[3], d)), float(np.polyval(cy[3], d))
        m = math.hypot(x1, y1)
        num = x1 * y2 - y1 * x2
        kappa = num / (m * m * m)
        dnum = x1 * y3 - y1 * x3
        dm = (x1 * x2 + y1 * y2) / m
        dkappa = (dnum * m - 3.0 * num * dm) / (m**4)
        return m, math.atan2(y1, x1), kappa, dkappa

    def breakpoints(self) -> FloatArray:
        """Interior knots and every bend extremum, sorted, inside (0, 1).

        d(bend)/dq jumps at the knots of a cubic spline, so each knot span is integrated
        separately (restart at a discontinuity). Inside a span the bend's extrema are the real
        roots of P = N' |r'|^2 - 3 N (x'x'' + y'y''), N = x'y'' - y'x'', a polynomial of degree
        4k - 6 built exactly from the piece's coefficients. A breadcrumb lands on each one.
        """
        out = [float(v) for v in self.knots[1:-1]]
        if self._deg >= 3:
            for i in range(self._lo.size):
                cx, cy = self._cx[i], self._cy[i]
                x1, x2, x3 = (np.poly1d(c) for c in cx[1:4])
                y1, y2, y3 = (np.poly1d(c) for c in cy[1:4])
                num = x1 * y2 - y1 * x2
                poly = (x1 * y3 - y1 * x3) * (x1 * x1 + y1 * y1) - 3 * num * (x1 * x2 + y1 * y2)
                width = float(self._hi[i] - self._lo[i])
                for r in np.roots(poly.coeffs) if poly.order > 0 else []:
                    if abs(r.imag) <= 1e-12 * width and 0.0 < r.real < width:
                        out.append(float(self._lo[i] + r.real))
        return np.unique(np.asarray(out, dtype=np.float64))

    def bend_crossings(self, level: float) -> FloatArray:
        """Every q inside (0, 1) where |bend| = level, sorted.

        Inside a span |bend| = level is N^2 = level^2 |r'|^6 with N = x'y'' - y'x'', a
        polynomial of degree 6k - 6 built exactly from the piece's coefficients; its real
        roots inside the span are the crossings. Knots are left to ``breakpoints``.
        """
        out: list[float] = []
        if self._deg >= 2:
            for i in range(self._lo.size):
                cx, cy = self._cx[i], self._cy[i]
                x1, x2 = (np.poly1d(c) for c in cx[1:3])
                y1, y2 = (np.poly1d(c) for c in cy[1:3])
                num = x1 * y2 - y1 * x2
                speed2 = x1 * x1 + y1 * y1
                poly = num * num - (level * level) * speed2 * speed2 * speed2
                width = float(self._hi[i] - self._lo[i])
                for r in np.roots(poly.coeffs) if poly.order > 0 else []:
                    if abs(r.imag) <= 1e-12 * width and 0.0 < r.real < width:
                        out.append(float(self._lo[i] + r.real))
        return np.unique(np.asarray(out, dtype=np.float64))


def _cap(kappa: float, dkappa: float) -> tuple[float, float]:
    """Corner limit on v^2 and its rate d/dq: cruise unless the bend is sharper than one unit."""
    k = abs(kappa)
    if k * _CRUISE * _CRUISE <= _GRIP:
        return _CRUISE * _CRUISE, 0.0
    return _GRIP / k, -math.copysign(1.0, kappa) * _GRIP * dkappa / (kappa * kappa)


def _budget(w: float, kappa: float) -> float:
    """Longitudinal grip left at v^2 = w on a bend kappa (friction circle)."""
    a_n = w * kappa
    return math.sqrt(max(0.0, _GRIP * _GRIP - a_n * a_n))


# Modes of one speed pass (a hybrid system: one smooth vector field per mode).
FREE, AT_CRUISE, AT_CORNER = 0, 1, 2


def _pass_rate(mode: int, w: float, kappa: float, m: float, dkappa: float) -> float:
    """d(v^2)/dx of a pass in ``mode`` (``dkappa`` = d(bend)/dx in the pass direction).

    Each mode keeps its own formula across a whole step, even at stage points on the far side
    of a switch: free = 2 * budget * ds/dx; at cruise = 0; at a corner = d(1/|bend|)/dx.
    """
    if mode == FREE:
        return 2.0 * _budget(w, kappa) * m
    if mode == AT_CRUISE:
        return 0.0
    return -math.copysign(1.0, kappa) * _GRIP * dkappa / (kappa * kappa)


def _pass_valid(mode: int, w: float, kappa: float, m: float, cap: float, dcap: float) -> bool:
    """Whether the pass may stay in ``mode``: free below the cap; on the cap while grip can
    keep up with it (cap not rising faster than the pass can accelerate), and on the same cap."""
    corner = abs(kappa) * _CRUISE * _CRUISE > _GRIP
    if mode == FREE:
        return w <= cap
    if mode == AT_CRUISE and corner:
        return False
    if mode == AT_CORNER and not corner:
        return False
    return dcap <= 2.0 * _budget(cap, kappa) * m


def _pass_pick(
    w: float, kappa: float, m: float, cap: float, dcap: float, rtol: float, atol: float
) -> int:
    """Mode at a restart: on the cap if within the error tolerance of it and grip keeps up."""
    if w >= cap - (atol + rtol * cap) and dcap <= 2.0 * _budget(cap, kappa) * m:
        return AT_CORNER if abs(kappa) * _CRUISE * _CRUISE > _GRIP else AT_CRUISE
    return FREE


@dataclass(frozen=True, slots=True)
class _Steps:
    x: FloatArray
    y: FloatArray
    slope_in: FloatArray
    slope_out: FloatArray
    step_err: FloatArray
    events: FloatArray
    modes: tuple[tuple[int, ...], ...]
    rejected: int

    def interval(self, x: float) -> int:
        """Index i of the step [x_i, x_i+1] that contains x."""
        return int(np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.x.size - 2))

    def dense(self, x: float, j: int) -> float:
        """Component j at x from the cubic Hermite through each step's end values and slopes."""
        i = self.interval(x)
        x0, x1 = float(self.x[i]), float(self.x[i + 1])
        h = x1 - x0
        t = (x - x0) / h if h > 0.0 else 0.0
        y0, y1 = float(self.y[i, j]), float(self.y[i + 1, j])
        d0, d1 = float(self.slope_out[i, j]) * h, float(self.slope_in[i + 1, j]) * h
        t2, t3 = t * t, t * t * t
        return (
            (2 * t3 - 3 * t2 + 1) * y0
            + (t3 - 2 * t2 + t) * d0
            + (-2 * t3 + 3 * t2) * y1
            + (t3 - t2) * d1
        )


Mode = tuple[int, ...]
Field = Callable[[float, FloatArray, Mode], FloatArray]


def _start_step(
    f: Field,
    mode: Mode,
    x0: float,
    y: FloatArray,
    k1: FloatArray,
    span: float,
    rtol: float,
    atol: float,
) -> float:
    """Starting step: Hairer, Norsett & Wanner I, p. 169 (as cited in arXiv:1806.08693).

    ``span`` is signed (negative for a pass that runs backwards); the result is a magnitude.
    """
    sign = math.copysign(1.0, span)
    span = abs(span)
    sc0 = atol + np.abs(y) * rtol
    d0 = float(np.max(np.abs(y) / sc0))
    d1 = float(np.max(np.abs(k1) / sc0))
    h0 = min(1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1, span)
    d2 = float(np.max(np.abs(f(x0 + sign * h0, y + sign * h0 * k1, mode) - k1) / sc0)) / h0
    big = max(d1, d2)
    h1 = max(1e-6, h0 * 1e-3) if big <= 1e-15 else (0.01 / big) ** (1.0 / _ERR_ORDER)
    return min(100.0 * h0, h1, span)


def _bs23(
    f: Field, mode: Mode, x: float, y: FloatArray, ka: FloatArray, h: float, x_new: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One Bogacki-Shampine step in one mode: (y_new, slope at the end, embedded error)."""
    kb = f(x + _BS_C[1] * h, y + h * 0.5 * ka, mode)
    kc = f(x + _BS_C[2] * h, y + h * 0.75 * kb, mode)
    y_new = y + h * (_BS_B[0] * ka + _BS_B[1] * kb + _BS_B[2] * kc)
    kd = f(x_new, y_new, mode)
    err_vec = h * (_BS_E[0] * ka + _BS_E[1] * kb + _BS_E[2] * kc + _BS_E[3] * kd)
    return y_new, kd, err_vec


def _ride_adaptive(
    f: Field,
    y0: FloatArray,
    x0: float,
    x1: float,
    *,
    pick: Callable[[float, FloatArray], Mode],
    valid: Callable[[float, FloatArray, Mode], bool],
    project: Callable[[float, FloatArray, Mode], FloatArray],
    breaks: FloatArray,
    rtol: float,
    atol: float,
    max_steps: int = 200_000,
) -> _Steps:
    """Integrate a hybrid system y' = f(x, y, mode) with BS3(2) and the Gustafsson controller.

    Inside a step the mode is fixed, so every stage uses one smooth vector field. ``valid``
    says whether the mode still holds at the end of a step; if not, the switch is an event,
    bracketed to 1e-12 of the span by bisection on the step, and the step lands just past it.
    ``breaks`` are known kinks of f, landed on exactly. At each landing ``pick`` chooses the
    mode, ``project`` puts the state on that mode's constraint (the cap), and the method
    restarts (fresh slope, fresh controller memory). Returns every accepted step (the
    breadcrumbs), the slopes on each side, and the step the controller asked for at each one,
    which landing does not shorten.
    """
    span = x1 - x0
    d = math.copysign(1.0, span)  # direction: a pass may run from x0 down to x1
    tiny = 1e-12 * abs(span)
    inside = [float(v) for v in breaks if min(x0, x1) + tiny < v < max(x0, x1) - tiny]
    stops = sorted(inside, key=lambda v: d * v) + [x1]
    y = np.asarray(y0, dtype=np.float64)
    mode = pick(x0, y)
    y = project(x0, y, mode)
    k1 = f(x0, y, mode)
    h = _start_step(f, mode, x0, y, k1, span, rtol, atol)

    # s_in[k]: slope arriving at crumb k; s_out[k]: slope leaving it (one-sided at restarts).
    xs, ys, s_in, s_out, errs, events = [x0], [y.copy()], [k1.copy()], [k1.copy()], [], []
    step_modes: list[Mode] = []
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
            y_new, kd, err_vec = _bs23(f, mode, x, y, k1, d * h_try, x_new)
            switched = not valid(x_new, y_new, mode)
            if switched:
                lo, hi = 0.0, h_try
                while hi - lo > tiny:
                    mid = 0.5 * (lo + hi)
                    y_mid = _bs23(f, mode, x, y, k1, d * mid, x + d * mid)[0]
                    lo, hi = (mid, hi) if valid(x + d * mid, y_mid, mode) else (lo, mid)
                h_try = hi
                x_new = x + d * h_try
                y_new, kd, err_vec = _bs23(f, mode, x, y, k1, d * h_try, x_new)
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
            shortened = landing or switched

            # A step no longer than the event resolution (one bisection bracket) is taken as is.
            if err <= 1.0 or h_try <= 2.0 * tiny:
                step_modes.append(mode)
                x = x_new
                restart = switched or x == stop
                if restart:
                    if switched:
                        events.append(x)
                    mode = pick(x, y_new)
                    y_new = project(x, y_new, mode)
                y = y_new
                xs.append(x)
                ys.append(y.copy())
                s_in.append(kd.copy())
                # A landing step was cut on purpose: keep the controller's own step size.
                h = h if shortened else h_next
                errs.append(err)
                just_rejected = False
                if restart:
                    k1 = f(x, y, mode)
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
    sin_arr, sout_arr, h_arr = np.asarray(s_in), np.asarray(s_out), np.asarray(errs)
    modes = tuple(step_modes)
    if d < 0.0:
        # Store ascending: the slope that arrived at a crumb is the one leaving it to the right.
        x_arr, y_arr, h_arr = x_arr[::-1], y_arr[::-1], h_arr[::-1]
        sin_arr, sout_arr = sout_arr[::-1], sin_arr[::-1]
        modes = modes[::-1]
    return _Steps(
        x=x_arr,
        y=y_arr,
        slope_in=sin_arr,
        slope_out=sout_arr,
        step_err=h_arr,
        events=np.sort(np.asarray(events)),
        modes=modes,
        rejected=rejected,
    )


@dataclass(frozen=True, slots=True)
class Ride:
    """Breadcrumbs of one Tracer ride; every array is indexed by breadcrumb."""

    param: FloatArray
    distance: FloatArray
    time: FloatArray
    height: FloatArray
    heading: FloatArray
    bend: FloatArray
    speed: FloatArray
    braking: FloatArray
    side_force: FloatArray
    swing: FloatArray
    ride_time: FloatArray
    heat: FloatArray
    hot: tuple[tuple[float, float], ...]
    rejected_steps: int
    rtol: float
    atol: float

    def hot_segments(self) -> tuple[tuple[float, float], ...]:
        """Stretches of the straightened string that are corners (|bend| above the corner
        bend, where grip caps the speed below cruise), as (distance start, distance end).
        Breadcrumbs land on every |bend| crossing, so the edges are exact."""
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
    """Ride the exact path: backward braking sweep, then the forward ride with the cabin."""
    breaks = np.union1d(path.breakpoints(), path.bend_crossings(_CORNER_BEND))

    def geo(q: float, span: int | None = None) -> tuple[float, float, float, float, float, float]:
        """(m, heading, bend, cap, d cap/dq, d bend/dq) at q on piece ``span``."""
        m, theta, kappa, dkappa = path.local(q, span)
        cap, dcap = _cap(kappa, dkappa)
        return m, theta, kappa, cap, dcap, dkappa

    def project(q: float, y: FloatArray, j: int, pass_mode: int, span: int) -> FloatArray:
        out = y.copy()
        cap = geo(q, span)[3]
        out[j] = cap if pass_mode != FREE else min(max(out[j], 0.0), cap)
        return out

    def pick_pass(q: float, w: float, sign: float, span: int) -> int:
        m, _, kappa, cap, dcap, _ = geo(q, span)
        return _pass_pick(w, kappa, m, cap, sign * dcap, rtol, atol)

    def valid_pass(q: float, w: float, sign: float, pass_mode: int, span: int) -> bool:
        m, _, kappa, cap, dcap, _ = geo(q, span)
        return _pass_valid(pass_mode, w, kappa, m, cap, sign * dcap)

    # Backward sweep, run from q = 1 down to 0: the fastest the Tracer may go and still brake
    # in time. Its rate per unit of backward travel is the pass rate; per unit q it is minus.
    def f_back(q: float, y: FloatArray, mode: Mode) -> FloatArray:
        m, _, kappa, _, _, dkappa = geo(q, mode[0])
        return np.array([-_pass_rate(mode[1], float(y[0]), kappa, m, -dkappa)])

    def pick_back(q: float, y: FloatArray) -> Mode:
        span = path.span(q, forward=False)
        return span, pick_pass(q, float(y[0]), -1.0, span)

    back = _ride_adaptive(
        f_back,
        np.array([geo(1.0, path.span(1.0, forward=False))[3]]),
        1.0,
        0.0,
        pick=pick_back,
        valid=lambda q, y, md: valid_pass(q, float(y[0]), -1.0, md[1], md[0]),
        project=lambda q, y, md: project(q, y, 0, md[1], md[0]),
        breaks=breaks,
        rtol=rtol,
        atol=atol,
    )

    # Where the braking pass changes mode (at an event or a restart on a break) its rate jumps.
    # Between those points (segments, in q) its mode is fixed, and the forward ride carries the
    # segment in its own mode and lands on every change.
    pass_modes = [md[1] for md in back.modes]
    changes = [i for i in range(1, len(pass_modes)) if pass_modes[i] != pass_modes[i - 1]]
    q_events = np.asarray([float(back.x[i]) for i in changes], dtype=np.float64)
    seg_mode = [pass_modes[0]] + [pass_modes[i] for i in changes]

    def pass_value(raw: float, pass_mode: int, cap: float) -> float:
        """A pass pinned to the cap is worth the cap; a free pass never exceeds it."""
        return cap if pass_mode != FREE else min(raw, cap)

    def w_back(q: float, span: int, seg: int) -> float:
        """Braking limit v^2 at q, from the backward pass's dense output."""
        raw = back.dense(q, 0)
        if not raw > 0.0:
            raise RuntimeError("Tracer braking limit left the positive range")
        return pass_value(raw, seg_mode[seg], geo(q, span)[3])

    def use_forward(w_f: float, fwd_mode: int, w_b: float, back_mode: int) -> bool:
        """The ride is the slower pass. On a tie, a free pass wins over one pinned to the cap:
        a pinned pass would change speed with no grip left (a_T needs budget, and on a corner
        limit the whole budget is a_N), which the friction circle forbids."""
        if w_f != w_b:
            return w_f < w_b
        return fwd_mode == FREE or back_mode != FREE

    def ride_state(
        q: float, w_f_raw: float, span: int, seg: int, fwd_mode: int, use_fwd: bool
    ) -> tuple[float, ...]:
        """(m, heading, bend, v^2, d(v^2)/dq) of the ride on the given branch."""
        m, theta, kappa, cap, _, dkappa = geo(q, span)
        if use_fwd:
            w_f = pass_value(w_f_raw, fwd_mode, cap)
            return m, theta, kappa, w_f, _pass_rate(fwd_mode, w_f, kappa, m, dkappa)
        w_b = w_back(q, span, seg)
        return m, theta, kappa, w_b, -_pass_rate(seg_mode[seg], w_b, kappa, m, -dkappa)

    two_zeta_omega = 2.0 * _CABIN_DAMPING * _CABIN_OMEGA
    omega2 = _CABIN_OMEGA * _CABIN_OMEGA

    def loads(
        q: float, y: FloatArray, mode: Mode
    ) -> tuple[float, float, float, float, float, float]:
        """(m, heading, bend, speed, a_T, a_N); a_T = d(v^2 / 2)/ds, a_N = v^2 * bend."""
        m, theta, kappa, w, dw = ride_state(
            q, float(y[1]), mode[0], mode[1], mode[2], bool(mode[3])
        )
        w = max(w, 0.0)
        return m, theta, kappa, math.sqrt(w), 0.5 * dw / m / _GRIP, w * kappa / _GRIP

    # Forward state: [distance, v^2 forward pass, ride time, cabin angle, cabin rate].
    # Mode: (spline piece, braking segment, forward pass mode, forward branch active).
    def f_fwd(q: float, y: FloatArray, mode: Mode) -> FloatArray:
        m, theta, kappa, v, a_t, a_n = loads(q, y, mode)
        dkappa = geo(q, mode[0])[5]
        a_x = a_t * math.cos(theta) - a_n * math.sin(theta)
        dt = m / v
        return np.array(
            [
                m,
                _pass_rate(mode[2], float(y[1]), kappa, m, dkappa),
                dt,
                float(y[4]) * dt,
                (-omega2 * (float(y[3]) + a_x) - two_zeta_omega * float(y[4])) * dt,
            ]
        )

    def pick_fwd(q: float, y: FloatArray) -> Mode:
        span = path.span(q)
        seg = int(np.clip(np.searchsorted(q_events, q, side="right"), 0, len(seg_mode) - 1))
        pm = pick_pass(q, float(y[1]), 1.0, span)
        w_f = pass_value(float(y[1]), pm, geo(q, span)[3])
        fwd = use_forward(w_f, pm, w_back(q, span, seg), seg_mode[seg])
        return span, seg, pm, int(fwd)

    def valid_fwd(q: float, y: FloatArray, mode: Mode) -> bool:
        span, seg, pm, _ = mode
        if not valid_pass(q, float(y[1]), 1.0, pm, span):
            return False
        w_f = pass_value(float(y[1]), pm, geo(q, span)[3])
        return bool(mode[3]) == use_forward(w_f, pm, w_back(q, span, seg), seg_mode[seg])

    w0 = geo(0.0, path.span(0.0))[3]
    y_init = np.array([0.0, w0, 0.0, 0.0, 0.0])
    mode0 = pick_fwd(0.0, y_init)
    _, theta0, _, _, at0, an0 = loads(0.0, y_init, mode0)
    # The cabin starts at rest in its quasi-static lean (phi = -a_x, the steady solution).
    y_init[3] = -(at0 * math.cos(theta0) - an0 * math.sin(theta0))
    fwd = _ride_adaptive(
        f_fwd,
        y_init,
        0.0,
        1.0,
        pick=pick_fwd,
        valid=valid_fwd,
        project=lambda q, y, md: project(q, y, 1, md[2], md[0]),
        breaks=np.concatenate([breaks, q_events]),
        rtol=rtol,
        atol=atol,
    )
    modes = [pick_fwd(float(qq), yy) for qq, yy in zip(fwd.x, fwd.y, strict=True)]

    n = fwd.x.size
    cols = np.empty((n, 8))
    for i, (qq, yy) in enumerate(zip(fwd.x, fwd.y, strict=True)):
        tau, u = path.point(float(qq))
        m, theta, kappa, v, a_t, a_n = loads(float(qq), yy, modes[i])
        cols[i] = (tau, u, theta, kappa, v, a_t, a_n, m)

    # Heat: the step density the error control asks for (equidistribution monitor). A step's
    # scaled error obeys err ~ C h^3 (third-order local error of the embedded pair), so the
    # steps per unit length needed to hold err = 1 are err^(1/3) / h, whatever length the step
    # actually had (landings on knots and events cut steps short, which must not count as
    # heat). Per step in arc length: err^(1/3) / ds. At a crumb: the length-weighted mean of
    # its two steps. Scaled so the length-weighted mean over the ride is 1.
    distance = fwd.y[:, 0]
    ds = np.diff(distance)
    weight = np.cbrt(fwd.step_err)
    if n >= 2 and float(np.sum(ds)) > 0.0:
        num = np.zeros(n)
        den = np.zeros(n)
        num[:-1] += weight
        num[1:] += weight
        den[:-1] += ds
        den[1:] += ds
        density = num / np.maximum(den, np.finfo(float).tiny)
        total = float(np.trapezoid(density, distance))
        heat = density * float(distance[-1]) / total if total > 0.0 else np.ones(n)
    else:
        heat = np.ones(n)

    # Hot strip: steps whose |bend| is above the corner bend. Every crossing is a breadcrumb,
    # so |bend| - corner keeps one sign on each step and its midpoint decides the step.
    hot_step = [
        abs(path.local(0.5 * float(fwd.x[i] + fwd.x[i + 1]))[2]) > _CORNER_BEND
        for i in range(n - 1)
    ]
    hot: list[tuple[float, float]] = []
    for i, is_hot in enumerate(hot_step):
        if not is_hot:
            continue
        a, b = float(distance[i]), float(distance[i + 1])
        if hot and hot[-1][1] == a:
            hot[-1] = (hot[-1][0], b)
        else:
            hot.append((a, b))

    return Ride(
        param=fwd.x,
        distance=distance,
        time=cols[:, 0],
        height=cols[:, 1],
        heading=np.unwrap(cols[:, 2]),
        bend=cols[:, 3],
        speed=cols[:, 4],
        braking=cols[:, 5],
        side_force=cols[:, 6],
        swing=fwd.y[:, 3],
        ride_time=fwd.y[:, 2],
        heat=heat,
        hot=tuple((a, b) for a, b in hot if b > a),
        rejected_steps=back.rejected + fwd.rejected,
        rtol=rtol,
        atol=atol,
    )
