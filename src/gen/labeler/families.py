"""Compositional analytic form builder for ``Rune(y, x, m, osc)`` and ``RuneCombo``.

Every rune form is built directly from ``(y, x, m, osc)`` on window-local time
``x = (tau - tau_start) / (tau_end - tau_start)`` in ``[0, 1]`` with a strict two-phase split:

1. **Size** (``params[:n_size]``): unconstrained linear amplitudes solved in closed form by OLS
   (including ``(c1, c2)`` in ``log:plain:m2``, where same-sign gives bi-exponential and
   opposite-sign gives pulse without any separate ``s`` flag).
2. **Shape** (``params[n_size:]``): dimensionless curve parameters, written so any crop stays
   inside the same family.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from lib.types import FloatArray
from src.gen.types import Rune, RuneCombo, XAxis, YAxis

StartFn = Callable[[FloatArray, FloatArray], list[FloatArray]]
EvalFn = Callable[[FloatArray, FloatArray], FloatArray]
UpperFn = Callable[[int], FloatArray]


@dataclass(frozen=True, slots=True)
class Form:
    """Pure analytic form of a rune, with size/shape split, bounds, and profile starts."""

    name: str
    evaluate: EvalFn
    lower: FloatArray
    upper: FloatArray
    starts: StartFn
    n_size: int = 2
    upper_for_n: UpperFn | None = None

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
    """Closed-form linear least squares for u ≈ a + c * basis."""
    design = np.column_stack([np.ones_like(basis), basis])
    coef, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coef[0]), float(coef[1])


def _top_starts(
    evaluate: EvalFn,
    candidates: list[FloatArray],
    x: FloatArray,
    u: FloatArray,
    *,
    limit: int = 3,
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


# --- Atomic basis primitives ------------------------------------------------------------


def _g_log(x: FloatArray, b: float) -> FloatArray:
    if b <= 1e-9:
        return x
    return np.log1p(b * x) / b


def _g_exp(x: FloatArray, k: float) -> FloatArray:
    if k <= 1e-9:
        return x
    return (1.0 - np.exp(-k * x)) / k


def _g_power(x: FloatArray, b: float, p: float) -> FloatArray:
    if b <= 1e-9:
        return x
    if abs(p) <= 1e-6:
        return np.log1p(b * x) / b
    return np.expm1(p * np.log1p(b * x)) / (b * p)


def _g_logit(x: FloatArray, r: float, mid: float) -> FloatArray:
    z = np.clip(r * (x - mid), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _g_log_logit(x: FloatArray, n: float, mid: float, c: float) -> FloatArray:
    xs = np.maximum(x + c, 1e-12)
    ms = max(mid + c, 1e-12)
    z = np.clip(n * np.log(xs / ms), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _osc_wmax(n_obs: int) -> float:
    """Nyquist-safe angular frequency cap (>= 4 dots per cycle, >= 1.25 cycles)."""
    max_cycles = min(4.5, max(1.25, (n_obs - 1) / 4.0))
    return float(2.0 * np.pi * max_cycles)


# --- Evaluators & starts ----------------------------------------------------------------


def _plain(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * x


def _plain_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    a, c = _ols_affine(x, u)
    return [_arr(a, c)]


def _log_x(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_log(x, max(float(p[2]), 1e-9))


def _log_x_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for b in (0.5, 4.0, 25.0, 200.0):
        a, c = _ols_affine(_g_log(x, b), u)
        out.append(_arr(a, c, b))
    return _top_starts(_log_x, out, x, u, limit=3)


def _log_y(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_exp(x, max(float(p[2]), 1e-9))


def _log_y_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for k in (0.5, 3.0, 10.0, 30.0):
        a, c = _ols_affine(_g_exp(x, k), u)
        out.append(_arr(a, c, k))
    return _top_starts(_log_y, out, x, u, limit=3)


def _log_log(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_power(x, max(float(p[2]), 1e-9), float(p[3]))


def _log_log_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for b in (1.0, 20.0, 400.0):
        for pval in (-0.5, 0.25, 0.5, 0.75):
            a, c = _ols_affine(_g_power(x, b, pval), u)
            out.append(_arr(a, c, b, pval))
    return _top_starts(_log_log, out, x, u, limit=3)


def _two_exp(x: FloatArray, p: FloatArray) -> FloatArray:
    """c1 * exp(-k1 * x) + c2 * exp(-(k1 + dk) * x) with unconstrained real (c1, c2)."""
    k1 = float(p[2])
    k2 = k1 + float(p[3])
    return p[0] * np.exp(-k1 * x) + p[1] * np.exp(-k2 * x)


def _two_exp_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for k1 in (0.3, 1.5, 5.0):
        e1 = np.exp(-k1 * x)
        for dk in (1.5, 6.0, 20.0):
            e2 = np.exp(-(k1 + dk) * x)
            coef, *_ = np.linalg.lstsq(np.column_stack([e1, e2]), u, rcond=None)
            out.append(_arr(float(coef[0]), float(coef[1]), k1, dk))
    return _top_starts(_two_exp, out, x, u, limit=3)


def _logit(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_logit(x, float(p[2]), float(p[3]))


def _logit_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for r in (6.0, 18.0):
        for mid in (0.25, 0.5, 0.75):
            a, c = _ols_affine(_g_logit(x, r, mid), u)
            out.append(_arr(a, c, r, mid))
    return _top_starts(_logit, out, x, u, limit=3)


def _log_logit(x: FloatArray, p: FloatArray) -> FloatArray:
    return p[0] + p[1] * _g_log_logit(x, float(p[2]), float(p[3]), float(p[4]))


def _log_logit_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    out: list[FloatArray] = []
    for n in (2.0, 5.0, 12.0):
        for mid in (0.25, 0.5, 0.75):
            for c0 in (0.0, 0.25):
                a, c = _ols_affine(_g_log_logit(x, n, mid, c0), u)
                out.append(_arr(a, c, n, mid, c0))
    return _top_starts(_log_logit, out, x, u, limit=3)


def _plain_osc(x: FloatArray, p: FloatArray) -> FloatArray:
    """Pure sustained harmonic wave a + A cos(w x) + B sin(w x) (constant envelope, w >= 2*pi)."""
    w = float(p[3])
    return p[0] + p[1] * np.cos(w * x) + p[2] * np.sin(w * x)


def _plain_osc_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    ones = np.ones_like(x)
    w_max = _osc_wmax(int(x.size))
    out: list[FloatArray] = []
    for cyc in (1.1, 1.6, 2.25, 3.25):
        w = 2.0 * np.pi * cyc
        if w > w_max:
            continue
        design = np.column_stack([ones, np.cos(w * x), np.sin(w * x)])
        coef, *_ = np.linalg.lstsq(design, u, rcond=None)
        out.append(_arr(float(coef[0]), float(coef[1]), float(coef[2]), w))
    return _top_starts(_plain_osc, out, x, u, limit=3)


def _log_osc(x: FloatArray, p: FloatArray) -> FloatArray:
    """Exponentially damped wave a + exp(-z x) * (A cos(w x) + B sin(w x)), w >= 2*pi."""
    z, w = float(p[3]), float(p[4])
    env = np.exp(-z * x)
    return p[0] + env * (p[1] * np.cos(w * x) + p[2] * np.sin(w * x))


def _log_osc_starts(x: FloatArray, u: FloatArray) -> list[FloatArray]:
    ones = np.ones_like(x)
    w_max = _osc_wmax(int(x.size))
    out: list[FloatArray] = []
    for cyc in (1.1, 1.6, 2.25, 3.25):
        w = 2.0 * np.pi * cyc
        if w > w_max:
            continue
        cos_w, sin_w = np.cos(w * x), np.sin(w * x)
        for z in (0.0, 1.5, 3.5):
            env = np.exp(-z * x)
            design = np.column_stack([ones, env * cos_w, env * sin_w])
            coef, *_ = np.linalg.lstsq(design, u, rcond=None)
            out.append(_arr(float(coef[0]), float(coef[1]), float(coef[2]), z, w))
    return _top_starts(_log_osc, out, x, u, limit=3)


_INF = 1e3


@lru_cache(maxsize=64)
def build_form(rune: Rune) -> Form:
    """Compositional form builder: maps ``Rune(y, x, m, osc)`` directly to its analytic ``Form``."""
    y, x_ax, m, osc = rune.y, rune.x, rune.m, rune.osc

    if not osc and m == 1:
        if y is YAxis.PLAIN and x_ax is XAxis.PLAIN:
            return Form(rune.key, _plain, _arr(-_INF, -_INF), _arr(_INF, _INF), _plain_starts)
        if y is YAxis.PLAIN and x_ax is XAxis.LOG:
            return Form(
                rune.key,
                _log_x,
                _arr(-5.0, -1e4, 1e-6),
                _arr(5.0, 1e4, 1e4),
                _log_x_starts,
            )
        if y is YAxis.LOG and x_ax is XAxis.PLAIN:
            return Form(
                rune.key,
                _log_y,
                _arr(-5.0, -1e3, 1e-6),
                _arr(5.0, 1e3, 150.0),
                _log_y_starts,
            )
        if y is YAxis.LOG and x_ax is XAxis.LOG:
            return Form(
                rune.key,
                _log_log,
                _arr(-5.0, -1e4, 1e-6, -1.5),
                _arr(5.0, 1e4, 1e5, 0.95),
                _log_log_starts,
            )
        if y is YAxis.LOGIT and x_ax is XAxis.PLAIN:
            return Form(
                rune.key,
                _logit,
                _arr(-5.0, -10.0, 0.5, -1.5),
                _arr(5.0, 10.0, 300.0, 2.5),
                _logit_starts,
            )
        if y is YAxis.LOGIT and x_ax is XAxis.LOG:
            return Form(
                rune.key,
                _log_logit,
                _arr(-5.0, -10.0, 1.0, 0.02, 0.0),
                _arr(5.0, 10.0, 30.0, 2.0, 5.0),
                _log_logit_starts,
            )

    if not osc and m == 2 and y is YAxis.LOG and x_ax is XAxis.PLAIN:
        return Form(
            rune.key,
            _two_exp,
            _arr(-50.0, -50.0, 0.0, 0.2),
            _arr(50.0, 50.0, 60.0, 400.0),
            _two_exp_starts,
        )

    if osc and m == 1 and x_ax is XAxis.PLAIN:
        if y is YAxis.PLAIN:
            return Form(
                rune.key,
                _plain_osc,
                _arr(-5.0, -10.0, -10.0, float(2.0 * np.pi)),
                _arr(5.0, 10.0, 10.0, float(2.0 * np.pi * 4.5)),
                _plain_osc_starts,
                n_size=3,
                upper_for_n=lambda n: _arr(5.0, 10.0, 10.0, _osc_wmax(n)),
            )
        if y is YAxis.LOG:
            return Form(
                rune.key,
                _log_osc,
                _arr(-5.0, -10.0, -10.0, 0.0, float(2.0 * np.pi)),
                _arr(5.0, 10.0, 10.0, 15.0, float(2.0 * np.pi * 4.5)),
                _log_osc_starts,
                n_size=3,
                upper_for_n=lambda n: _arr(5.0, 10.0, 10.0, 15.0, _osc_wmax(n)),
            )

    raise ValueError(f"No analytic form implemented yet for rune {rune!r}")


def build_combo_form(combo: RuneCombo) -> Form:
    """Build an analytic form for linear drift + a single non-plain rune combination."""
    if len(combo.terms) == 1:
        return build_form(combo.terms[0])
    plain_term = Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False)
    if len(combo.terms) == 2 and plain_term in combo.terms:
        other = next(t for t in combo.terms if t != plain_term)
        base = build_form(other)
        if other.osc and other.m == 1 and other.x is XAxis.PLAIN:
            if other.y is YAxis.PLAIN:
                # a + d*x + A cos(w x) + B sin(w x)
                def eval_po(x: FloatArray, p: FloatArray) -> FloatArray:
                    w = float(p[4])
                    return p[0] + p[1] * x + p[2] * np.cos(w * x) + p[3] * np.sin(w * x)

                def starts_po(x: FloatArray, u: FloatArray) -> list[FloatArray]:
                    ones = np.ones_like(x)
                    w_max = _osc_wmax(int(x.size))
                    out: list[FloatArray] = []
                    for cyc in (1.1, 1.6, 2.25, 3.25):
                        w = 2.0 * np.pi * cyc
                        if w > w_max:
                            continue
                        design = np.column_stack([ones, x, np.cos(w * x), np.sin(w * x)])
                        c, *_ = np.linalg.lstsq(design, u, rcond=None)
                        out.append(_arr(float(c[0]), float(c[1]), float(c[2]), float(c[3]), w))
                    return _top_starts(eval_po, out, x, u, limit=3)

                return Form(
                    combo.key,
                    eval_po,
                    _arr(-5.0, -20.0, -10.0, -10.0, float(2.0 * np.pi)),
                    _arr(5.0, 20.0, 10.0, 10.0, float(2.0 * np.pi * 4.5)),
                    starts_po,
                    n_size=4,
                    upper_for_n=lambda n: _arr(5.0, 20.0, 10.0, 10.0, _osc_wmax(n)),
                )
            if other.y is YAxis.LOG:
                # a + d*x + exp(-z x) * (A cos(w x) + B sin(w x))
                def eval_lo(x: FloatArray, p: FloatArray) -> FloatArray:
                    z, w = float(p[4]), float(p[5])
                    env = np.exp(-z * x)
                    return p[0] + p[1] * x + env * (p[2] * np.cos(w * x) + p[3] * np.sin(w * x))

                def starts_lo(x: FloatArray, u: FloatArray) -> list[FloatArray]:
                    ones = np.ones_like(x)
                    w_max = _osc_wmax(int(x.size))
                    out: list[FloatArray] = []
                    for cyc in (1.1, 1.6, 2.25, 3.25):
                        w = 2.0 * np.pi * cyc
                        if w > w_max:
                            continue
                        cw, sw = np.cos(w * x), np.sin(w * x)
                        for z in (0.0, 1.5, 3.5):
                            env = np.exp(-z * x)
                            design = np.column_stack([ones, x, env * cw, env * sw])
                            c, *_ = np.linalg.lstsq(design, u, rcond=None)
                            out.append(
                                _arr(float(c[0]), float(c[1]), float(c[2]), float(c[3]), z, w)
                            )
                    return _top_starts(eval_lo, out, x, u, limit=3)

                return Form(
                    combo.key,
                    eval_lo,
                    _arr(-5.0, -20.0, -10.0, -10.0, 0.0, float(2.0 * np.pi)),
                    _arr(5.0, 20.0, 10.0, 10.0, 15.0, float(2.0 * np.pi * 4.5)),
                    starts_lo,
                    n_size=4,
                    upper_for_n=lambda n: _arr(5.0, 20.0, 10.0, 10.0, 15.0, _osc_wmax(n)),
                )
        raise ValueError(f"Unsupported combo form for {combo!r} (base={base.name})")
    raise ValueError(f"No analytic combo form implemented yet for {combo!r}")


def frontier_runes() -> tuple[Rune, ...]:
    """Enumerate the identifiable ``Rune(y, x, m, osc)`` search frontier for AICc comparison.

    Generated systematically from the axes rather than hardcoded as preset shape names:
    all 6 single-term ``(y, x)`` runes, the identifiable 2-term linear-ODE rune ``log:plain:m2``,
    and the 2 oscillatory envelope runes ``plain:plain:m1:osc`` and ``log:plain:m1:osc``.
    """
    out: list[Rune] = [Rune(y, x, 1, False) for y in YAxis for x in XAxis]
    out.append(Rune(YAxis.LOG, XAxis.PLAIN, 2, False))
    out.append(Rune(YAxis.PLAIN, XAxis.PLAIN, 1, True))
    out.append(Rune(YAxis.LOG, XAxis.PLAIN, 1, True))
    return tuple(out)


def rivals_for(rune: Rune) -> tuple[Rune, ...]:
    """Compute structurally confusable frontier rivals directly from ``(y, x, m, osc)``."""
    pool = frontier_runes()
    rivals: list[Rune] = []
    for cand in pool:
        if cand == rune:
            continue
        diffs = (
            int(cand.y != rune.y)
            + int(cand.x != rune.x)
            + int(cand.m != rune.m)
            + int(cand.osc != rune.osc)
        )
        # 1-factor edits (same chart/axis/multiplicity/osc neighbor) are always rivals.
        if diffs == 1:
            rivals.append(cand)
            continue
        # Cross-log monotone confusion: plain:log:m1 <-> log:plain:m1.
        if (
            not rune.osc
            and not cand.osc
            and rune.m == 1
            and cand.m == 1
            and {rune.y, cand.y} == {YAxis.PLAIN, YAxis.LOG}
            and {rune.x, cand.x} == {XAxis.PLAIN, XAxis.LOG}
        ):
            rivals.append(cand)
            continue
        # Hump / wave / sigmoid non-monotone confusion: log:plain:m2 <-> osc / logit.
        if rune == Rune(YAxis.LOG, XAxis.PLAIN, 2, False) and cand in (
            Rune(YAxis.LOG, XAxis.PLAIN, 1, True),
            Rune(YAxis.PLAIN, XAxis.PLAIN, 1, True),
            Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False),
        ):
            rivals.append(cand)
            continue
        if rune.osc and cand == Rune(YAxis.LOG, XAxis.PLAIN, 2, False):
            rivals.append(cand)
            continue
        if rune.y is YAxis.LOGIT and cand == Rune(YAxis.LOG, XAxis.PLAIN, 2, False):
            rivals.append(cand)
            continue
    return tuple(rivals)
