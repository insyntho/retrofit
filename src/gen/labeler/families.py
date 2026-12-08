"""Pure analytic rune families for profile-likelihood window fitting and model comparison.

Every rune family is fit on window-local time ``x = (tau - tau_start) / (tau_end - tau_start)``
in ``[0, 1]`` and splits cleanly into two phases:

1. **Size** (``params[:n_size]``): linear offset/amplitude ``(a, s)``, component amplitudes
   ``(P, N)``, or linear sin/cos wave amplitudes ``(a, A, B)``, solved in closed form by linear
   least squares given the shape.
2. **Shape** (``params[n_size:]``): dimensionless curve parameters (rate, power, steepness,
   rate gap, damping/frequency, origin shift), written so any crop stays inside the same family.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lib.types import FloatArray
from src.gen.types import (
    LOG_LOG,
    LOG_X,
    LOG_Y,
    LOG_Y_DIFF,
    LOG_Y_OSC,
    LOG_Y_SUM,
    LOGIT,
    PLAIN,
    Rune,
)

StartFn = Callable[[FloatArray, FloatArray], list[FloatArray]]
EvalFn = Callable[[FloatArray, FloatArray], FloatArray]
UpperFn = Callable[[int], FloatArray]


@dataclass(frozen=True, slots=True)
class Form:
    """One pure analytic form of a rune, with size/shape split, bounds, and profile starts."""

    name: str
    evaluate: EvalFn
    lower: FloatArray
    upper: FloatArray
    starts: StartFn
    n_size: int = 2
    upper_for_n: UpperFn | None = None
    expensive: bool = False

    @property
    def n_params(self) -> int:
        return int(self.lower.size)

    @property
    def n_shape(self) -> int:
        return self.n_params - self.n_size

    def upper_for(self, n_obs: int) -> FloatArray:
        """Parameter upper bounds for a window with ``n_obs`` observations (e.g. Nyquist cap)."""
        if self.upper_for_n is not None:
            return self.upper_for_n(n_obs)
        return self.upper


def _arr(*vals: float) -> FloatArray:
    return np.asarray(vals, dtype=np.float64)


def _ols_affine(basis: FloatArray, u: FloatArray) -> tuple[float, float]:
    """Closed-form linear least squares for u ≈ a + s * basis."""
    design = np.column_stack([np.ones_like(basis), basis])
    coef, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coef[0]), float(coef[1])


def _top_starts(
    evaluate: EvalFn,
    candidates: list[FloatArray],
    x: FloatArray,
    u: FloatArray,
    *,
    limit: int = 4,
) -> list[FloatArray]:
    """Keep the ``limit`` lowest-RSS profile starts from a cheap closed-form grid."""
    if len(candidates) <= limit:
        return candidates
    scored: list[tuple[float, FloatArray]] = []
    for p0 in candidates:
        r = evaluate(x, p0) - u
        rss = float(np.dot(r, r)) if np.all(np.isfinite(r)) else float("inf")
        scored.append((rss, p0))
    scored.sort(key=lambda pair: pair[0])
    return [p0 for _, p0 in scored[:limit]]


# --- Plain: a + s * x -------------------------------------------------------------------


def _plain(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * x


def _plain_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    a, s = _ols_affine(x, u)
    return [_arr(a, s)]


# --- Log-X: a + s * ln(1 + b x) / b -----------------------------------------------------


def _g_log(x: FloatArray, b: float) -> FloatArray:
    if b <= 1e-9:
        return x
    return np.log1p(b * x) / b


def _log_x(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_log(x, max(float(p[2]), 1e-9))


def _log_x_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for b in (1e-3, 3.0, 30.0, 300.0):
        a, s = _ols_affine(_g_log(x, b), u)
        out.append(_arr(a, s, b))
    return out


# --- Log-Y (m=1): a + s * (1 - exp(-k x)) / k -------------------------------------------


def _g_exp(x: FloatArray, k: float) -> FloatArray:
    if k <= 1e-9:
        return x
    return -np.expm1(-k * x) / k


def _log_y(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_exp(x, max(float(p[2]), 1e-9))


def _log_y_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for k in (1e-3, 1.0, 4.0, 15.0):
        a, s = _ols_affine(_g_exp(x, k), u)
        out.append(_arr(a, s, k))
    return out


# --- Log-Log (shifted power): a + s * ((1 + b x)^p - 1) / (b p) -------------------------
# Smoothly contains Plain (b -> 0 or p = 1), Log-X (p -> 0), Sqrt (p = 0.5),
# and Reciprocal/hyperbola (p = -1) in one crop-invariant analytic basis.


def _g_power(x: FloatArray, b: float, power: float) -> FloatArray:
    if b <= 1e-9:
        return x
    log_term = np.log1p(b * x)
    if abs(power) < 1e-6:
        return log_term / b
    return np.expm1(np.clip(power * log_term, -40.0, 40.0)) / (b * power)


def _log_log(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_power(x, max(float(p[2]), 1e-9), float(p[3]))


def _log_log_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for b in (1.0, 20.0, 500.0, 1e4):
        for power in (-0.75, 0.25, 0.5, 0.75):
            a, s = _ols_affine(_g_power(x, b, power), u)
            out.append(_arr(a, s, b, power))
    return _top_starts(_log_log, out, x, u, limit=3)


# --- Log-Y (m=2, s=+1 or -1): P exp(-ks x) + s * N exp(-(ks + dk) x) --------------------


def _two_exp(sign: float) -> EvalFn:
    def evaluate(x: FloatArray, p: FloatArray) -> FloatArray:
        ks, dk = float(p[2]), float(p[3])
        return p[0] * np.exp(-ks * x) + sign * p[1] * np.exp(-(ks + dk) * x)

    return evaluate


def _two_exp_starts(sign: float, ks_grid: tuple[float, ...], dk_grid: tuple[float, ...]) -> StartFn:
    eval_fn = _two_exp(sign)

    def starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
        out: list[FloatArray] = []
        hi = max(float(np.max(u)), 1e-3)
        for ks in ks_grid:
            e_slow = np.exp(-ks * x)
            for dk in dk_grid:
                e_fast = sign * np.exp(-(ks + dk) * x)
                coef, *_ = np.linalg.lstsq(np.column_stack([e_slow, e_fast]), u, rcond=None)
                p_amp = max(float(coef[0]), 1e-3)
                n_amp = max(float(coef[1]), 1e-3)
                if p_amp > 40.0 * hi or n_amp > 40.0 * hi:
                    p_amp = n_amp = max(hi, 1e-3)
                out.append(_arr(p_amp, n_amp, ks, dk))
        return _top_starts(eval_fn, out, x, u, limit=3)

    return starts


_biexp_starts = _two_exp_starts(+1.0, (0.5, 2.0), (5.0, 25.0))
_pulse_starts = _two_exp_starts(-1.0, (0.5, 2.0, 6.0), (3.0, 15.0))


# --- Log-Y (m=2, osc=True): a + exp(-z x) * (A cos(w x) + B sin(w x)) -------------------
# Linearized phase: given (z, w), size=(a, A, B) is solved in closed form by 3x3 OLS.
# Nyquist cap on w prevents threading noise wiggles on sparse monotone windows.


def _osc_max_omega(n_obs: int) -> float:
    max_cycles = min(4.5, max(1.25, (max(n_obs, 2) - 1) / 4.0))
    return float(2.0 * np.pi * max_cycles)


def _osc_upper(n_obs: int) -> FloatArray:
    return _arr(5.0, 10.0, 10.0, 15.0, _osc_max_omega(n_obs))


def _log_y_osc(x: FloatArray, p: FloatArray) -> FloatArray:
    env = np.exp(-float(p[3]) * x)
    ang = float(p[4]) * x
    return p[0] + env * (p[1] * np.cos(ang) + p[2] * np.sin(ang))


def _log_y_osc_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    max_cyc = _osc_max_omega(int(x.size)) / (2.0 * np.pi)
    cyc_grid = [c for c in (1.1, 1.6, 2.25, 3.25) if c <= max_cyc]
    if not cyc_grid:
        cyc_grid = [max_cyc]
    out: list[FloatArray] = []
    ones = np.ones_like(x)
    for cyc in cyc_grid:
        w = 2.0 * np.pi * cyc
        cos_w = np.cos(w * x)
        sin_w = np.sin(w * x)
        for z in (0.0, 1.5, 3.5):
            env = np.exp(-z * x)
            design = np.column_stack([ones, env * cos_w, env * sin_w])
            coef, *_ = np.linalg.lstsq(design, u, rcond=None)
            out.append(_arr(float(coef[0]), float(coef[1]), float(coef[2]), z, w))
    return _top_starts(_log_y_osc, out, x, u, limit=3)


# --- Logit (symmetric + skewed log-logistic forms under one rune) -----------------------


def _g_logit(x: FloatArray, r: float, m: float) -> FloatArray:
    z = np.clip(r * (x - m), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_logit(x, float(p[2]), float(p[3]))


def _logit_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for r in (6.0, 18.0):
        for m in (0.25, 0.5, 0.75):
            a, s = _ols_affine(_g_logit(x, r, m), u)
            out.append(_arr(a, s, r, m))
    return _top_starts(_logit, out, x, u, limit=3)


def _g_log_logit(x: FloatArray, n: float, m: float, c: float) -> FloatArray:
    xs = np.maximum(x + c, 1e-12)
    ms = max(m + c, 1e-12)
    z = np.clip(n * np.log(xs / ms), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _log_logit(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_log_logit(x, float(p[2]), float(p[3]), float(p[4]))


def _log_logit_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for n in (2.0, 5.0, 12.0):
        for m in (0.25, 0.5, 0.75):
            for c in (0.0, 0.25):
                a, s = _ols_affine(_g_log_logit(x, n, m, c), u)
                out.append(_arr(a, s, n, m, c))
    return _top_starts(_log_logit, out, x, u, limit=3)


_INF = 1e3

# Exact nesting partial order: target -> richer rivals that contain target as a boundary limit.
# For these pairs the simpler target passes by parsimony when its AICc margin is >= 0.
# - PLAIN sits in LOGIT as r -> 0 around the inflection point.
# - LOG_Y sits in LOGIT in the tail (m << 0 or m >> 1).
# - LOG_Y_OSC enforces omega >= 2*pi (>= 1 full cycle), so it cannot degenerate to a line,
#   exponential, half-cycle sigmoid, or single-hump pulse.
NESTED_IN: dict[Rune, frozenset[Rune]] = {
    PLAIN: frozenset({LOG_X, LOG_Y, LOG_LOG, LOGIT}),
    LOG_X: frozenset({LOG_LOG}),
    LOG_Y: frozenset({LOG_LOG, LOG_Y_SUM, LOG_Y_DIFF, LOGIT}),
}

FAMILIES: dict[Rune, tuple[Form, ...]] = {
    PLAIN: (Form("plain", _plain, _arr(-_INF, -_INF), _arr(_INF, _INF), _plain_starts),),
    LOG_X: (
        Form(
            "log-x",
            _log_x,
            _arr(-5.0, -1e4, 1e-6),
            _arr(5.0, 1e4, 1e4),
            _log_x_starts,
        ),
    ),
    LOG_Y: (
        Form(
            "log-y",
            _log_y,
            _arr(-5.0, -1e3, 1e-6),
            _arr(5.0, 1e3, 150.0),
            _log_y_starts,
        ),
    ),
    LOG_LOG: (
        Form(
            "log-log",
            _log_log,
            _arr(-5.0, -1e4, 1e-6, -1.5),
            _arr(5.0, 1e4, 1e5, 0.95),
            _log_log_starts,
        ),
    ),
    LOG_Y_SUM: (
        Form(
            "log-y-m2-pos",
            _two_exp(+1.0),
            _arr(0.0, 0.0, 0.0, 0.2),
            _arr(10.0, 10.0, 60.0, 400.0),
            _biexp_starts,
        ),
    ),
    LOG_Y_DIFF: (
        Form(
            "log-y-m2-neg",
            _two_exp(-1.0),
            _arr(0.0, 0.0, 0.0, 0.2),
            _arr(50.0, 50.0, 60.0, 400.0),
            _pulse_starts,
        ),
    ),
    LOG_Y_OSC: (
        Form(
            "log-y-m2-osc",
            _log_y_osc,
            _arr(-5.0, -10.0, -10.0, 0.0, float(2.0 * np.pi)),
            _arr(5.0, 10.0, 10.0, 15.0, float(2.0 * np.pi * 4.5)),
            _log_y_osc_starts,
            n_size=3,
            upper_for_n=_osc_upper,
        ),
    ),
    LOGIT: (
        Form(
            "logit",
            _logit,
            _arr(-5.0, -10.0, 0.5, -1.5),
            _arr(5.0, 10.0, 300.0, 2.5),
            _logit_starts,
        ),
        Form(
            "logit-log-x",
            _log_logit,
            _arr(-5.0, -10.0, 1.0, 0.02, 0.0),
            _arr(5.0, 10.0, 30.0, 2.0, 5.0),
            _log_logit_starts,
        ),
    ),
}
