"""Closed-form (and one ODE) curve families used to label windows by model comparison.

Each Type is fit on window-local time ``x = (tau - tau_start) / (tau_end - tau_start)``
in ``[0, 1]``. Every family is written so that a time-shifted crop of a Type stays inside
the same family, because the window may start anywhere on the curve (evidence log E-001 C1).
Some Types have several forms (e.g. clearance vs uptake); the labeler keeps the best form.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import wrightomega

from retrofit.generator.types import ShapeType
from retrofit.types import FloatArray

StartFn = Callable[[FloatArray, FloatArray], list[FloatArray]]
EvalFn = Callable[[FloatArray, FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class Form:
    """One parametric form of a Type, with box bounds and data-driven start points."""

    name: str
    evaluate: EvalFn
    lower: FloatArray
    upper: FloatArray
    starts: StartFn

    @property
    def n_params(self) -> int:
        return int(self.lower.size)


def _arr(*vals: float) -> FloatArray:
    return np.asarray(vals, dtype=np.float64)


def _ends(x: FloatArray, u: FloatArray) -> tuple[float, float, float, float]:
    order = np.argsort(x, kind="stable")
    u_sorted = u[order]
    k = max(1, u_sorted.size // 4)
    first = float(np.mean(u_sorted[:k]))
    last = float(np.mean(u_sorted[-k:]))
    return first, last, float(np.min(u)), float(np.max(u))


# --- Linear: a + b x --------------------------------------------------------------------


def _linear(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * x


def _linear_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    return [_arr(first, last - first)]


# --- Exponential: c + A exp(-k x) ------------------------------------------------------


def _exponential(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * np.exp(-p[2] * x)


def _exponential_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    return [_arr(last, first - last, k) for k in (1.0, 4.0, 15.0)]


# --- Two-exponential linear compartment family -----------------------------------------
# u = P exp(-ks x) + s * N exp(-(ks + dk) x), P, N >= 0.
# s = +1: BiExponential (both terms clear). s = -1: Bateman Pulse (fast term subtracts).
# Both are solutions of the same linear 2-compartment system (evidence log E-004 C2).


def _two_exp(sign: float) -> EvalFn:
    def evaluate(x: FloatArray, p: FloatArray) -> FloatArray:
        ks, dk = p[2], p[3]
        return p[0] * np.exp(-ks * x) + sign * p[1] * np.exp(-(ks + dk) * x)

    return evaluate


def _biexp_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, hi = _ends(x, u)
    slow = max(last, 1e-3)
    fast = max(first - slow, 1e-3)
    return [_arr(slow, fast, ks, dk) for ks in (0.5, 2.0) for dk in (5.0, 25.0)]


def _pulse_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    _, _, _, hi = _ends(x, u)
    amp = max(2.0 * hi, 1e-3)
    return [_arr(amp, amp, ks, dk) for ks in (0.5, 2.0, 6.0) for dk in (3.0, 15.0)]


# --- Michaelis-Menten via Wright omega --------------------------------------------------
# Clearance: u = K * omega(ln(y0/K) + (y0 - V x)/K)  solves u' = -V u / (K + u), u(0) = y0.
# Uptake:    u = c + y0 - K * omega(ln(y0/K) + (y0 - V x)/K)  (product of the clearance).


def _mm_core(x: FloatArray, y0: float, v: float, k: float) -> FloatArray:
    z = np.log(y0 / k) + (y0 - v * x) / k
    return k * np.real(wrightomega(z))


def _mm_clear(x: FloatArray, p: FloatArray) -> FloatArray:
    return _mm_core(x, p[0], p[1], p[2])


def _mm_uptake(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] - _mm_core(x, p[1], p[2], p[3])


def _mm_clear_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    y0 = max(first, 1e-2)
    drop = max(first - last, 1e-2)
    return [_arr(y0, drop * f, k) for f in (1.0, 2.0) for k in (0.05, 0.3, 1.0)]


def _mm_uptake_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    rise = max(last - first, 1e-2)
    return [_arr(first, rise * 1.2, rise * f, k) for f in (1.0, 2.0) for k in (0.05, 0.3, 1.0)]


# --- Logistic and Gompertz (signed amplitude covers the inverted variants) ---------------


def _logistic(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] / (1.0 + np.exp(-p[2] * (x - p[3])))


def _gompertz(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * np.exp(-np.exp(-p[2] * (x - p[3])))


def _sigmoid_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    amp = last - first
    if abs(amp) < 1e-3:
        amp = 1e-3
    return [_arr(first, amp, r, m) for r in (6.0, 18.0) for m in (0.25, 0.5, 0.75)]


# --- Hill switch ODE: u' = kb + V u^n / (K^n + u^n) - d u, u(0) = u0 ---------------------


def _hill(x: FloatArray, p: FloatArray) -> FloatArray:
    u0, kb, v, k, n, d = (float(val) for val in p)
    kn = k**n

    def rhs(_t: float, s: FloatArray) -> FloatArray:
        uu = max(float(s[0]), 0.0)
        un = uu**n
        return np.array([kb + v * un / (kn + un) - d * uu])

    # solve_ivp needs strictly increasing t_eval; replicates repeat x, so solve on unique x.
    xs, inverse = np.unique(np.clip(x, 0.0, None), return_inverse=True)
    t_end = max(float(xs[-1]), 1e-9)
    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        [u0],
        t_eval=xs,
        method="LSODA",
        rtol=1e-6,
        atol=1e-9,
    )
    if not sol.success or sol.y.shape[1] != xs.size:
        return np.full_like(x, 1e6)
    return sol.y[0][inverse]


def _hill_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, hi = _ends(x, u)
    top = max(hi, 1e-2)
    # basal production kb = frac * d * K keeps the switch below threshold until it fires
    return [
        _arr(max(first, 0.0), frac * d * 0.35 * top, d * top, 0.35 * top, n, d)
        for d in (4.0, 8.0)
        for n in (2.5, 5.0)
        for frac in (0.3, 0.7)
    ]


# --- Sqrt and Log (Elovich) ---------------------------------------------------------------


def _sqrt(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + np.sqrt(np.maximum(p[1] + p[2] * x, 0.0))


def _sqrt_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    rise = max(last - first, 1e-2)
    return [_arr(first - np.sqrt(a), a, (rise + np.sqrt(a)) ** 2 - a) for a in (1e-3, 0.05, 0.5)]


def _log(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * np.log1p(p[2] * x)


def _log_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    first, last, _, _ = _ends(x, u)
    rise = max(last - first, 1e-2)
    return [_arr(first, rise / np.log1p(b), b) for b in (3.0, 30.0, 300.0)]


# --- Damped wave: c + A exp(-z x) cos(w x + phi) ------------------------------------------


def _wave(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * np.exp(-p[2] * x) * np.cos(p[3] * x + p[4])


def _wave_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    _, last, lo, hi = _ends(x, u)
    amp = max(0.5 * (hi - lo), 1e-3)
    return [
        _arr(last, amp, 1.0, 2.0 * np.pi * cyc, phi)
        for cyc in (0.75, 1.5, 2.5, 3.5)
        for phi in (0.0, 0.5 * np.pi, np.pi, -0.5 * np.pi)
    ]


_INF = 1e3

FAMILIES: dict[ShapeType, tuple[Form, ...]] = {
    ShapeType.LINEAR: (
        Form("line", _linear, _arr(-_INF, -_INF), _arr(_INF, _INF), _linear_starts),
    ),
    ShapeType.EXPONENTIAL: (
        Form(
            "exp",
            _exponential,
            _arr(-5.0, -10.0, 0.05),
            _arr(5.0, 10.0, 120.0),
            _exponential_starts,
        ),
    ),
    ShapeType.BIEXPONENTIAL: (
        Form(
            "biexp",
            _two_exp(+1.0),
            _arr(0.0, 0.0, 0.0, 0.2),
            _arr(10.0, 10.0, 60.0, 400.0),
            _biexp_starts,
        ),
    ),
    ShapeType.PULSE: (
        Form(
            "bateman",
            _two_exp(-1.0),
            _arr(0.0, 0.0, 0.0, 0.2),
            _arr(50.0, 50.0, 60.0, 400.0),
            _pulse_starts,
        ),
    ),
    ShapeType.MICHAELIS_MENTEN: (
        Form(
            "mm-clearance",
            _mm_clear,
            _arr(1e-3, 1e-3, 1e-3),
            _arr(10.0, 200.0, 10.0),
            _mm_clear_starts,
        ),
        Form(
            "mm-uptake",
            _mm_uptake,
            _arr(-2.0, 1e-3, 1e-3, 1e-3),
            _arr(3.0, 10.0, 200.0, 10.0),
            _mm_uptake_starts,
        ),
    ),
    ShapeType.LOGISTIC: (
        Form(
            "logistic",
            _logistic,
            _arr(-5.0, -10.0, 0.5, -1.5),
            _arr(5.0, 10.0, 300.0, 2.5),
            _sigmoid_starts,
        ),
    ),
    ShapeType.GOMPERTZ: (
        Form(
            "gompertz",
            _gompertz,
            _arr(-5.0, -10.0, 0.5, -1.5),
            _arr(5.0, 10.0, 300.0, 2.5),
            _sigmoid_starts,
        ),
    ),
    ShapeType.HILL: (
        Form(
            "hill-ode",
            _hill,
            _arr(0.0, 0.0, 0.0, 1e-3, 1.0, 0.05),
            _arr(5.0, 200.0, 500.0, 5.0, 10.0, 200.0),
            _hill_starts,
        ),
    ),
    ShapeType.SQRT: (
        Form(
            "sqrt",
            _sqrt,
            _arr(-10.0, 0.0, 0.0),
            _arr(10.0, 50.0, 500.0),
            _sqrt_starts,
        ),
    ),
    ShapeType.LOG: (
        Form(
            "elovich",
            _log,
            _arr(-5.0, 0.0, 1e-3),
            _arr(5.0, 20.0, 5000.0),
            _log_starts,
        ),
    ),
    ShapeType.DAMPED_WAVE: (
        Form(
            "damped-cos",
            _wave,
            _arr(-5.0, 0.0, 0.0, 0.5, -2.0 * np.pi),
            _arr(5.0, 10.0, 60.0, 80.0, 2.0 * np.pi),
            _wave_starts,
        ),
    ),
}
