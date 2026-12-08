"""Compositional Chart + Rune grammar and Stage-I pulled-taut string shape discovery.

Stage I (Retrofit) reads *shape* on the continuous pulled-taut string and Tracer ride —
completely independent of Stage-II numerical ODE parameter optimization:

1. ``Chart`` — 5 linearizing coordinate views (``plain``, ``log-x``, ``log-y``, ``log-log``,
   ``logit``) in which elementary curve shapes straighten out.
2. ``Rune(y, x, m, osc)`` and ``RuneCombo`` — pure compositional shape grammar; each rune maps
   to an ODE mechanism template (e.g. ``log:plain:m2`` with opposite signs -> ``Pulse``, same
   signs -> ``BiExponential``; ``logit:plain:m1`` -> ``Logistic``; ``logit:log:m1`` -> ``Hill``).
3. ``read_string_shape(curve)`` — scores compositional runes on the pulled-taut arc-length string
   via exact Schwarz BIC (zero magic constants) and returns the ranked shapes + confidence set.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares

from lib.types import FloatArray

if TYPE_CHECKING:
    from lib.curve.builder import Curve


class YAxis(StrEnum):
    """Vertical coordinate / amplitude-envelope axis of a Rune."""

    PLAIN = "plain"
    LOG = "log"
    LOGIT = "logit"


class XAxis(StrEnum):
    """Horizontal time-warp axis of a Rune."""

    PLAIN = "plain"
    LOG = "log"


class Chart(StrEnum):
    """Savant's 5 linearizing coordinate planes; runes and combos fall inside a chart."""

    PLAIN = "plain"
    LOG_X = "log-x"
    LOG_Y = "log-y"
    LOG_LOG = "log-log"
    LOGIT = "logit"


_YX_TO_CHART: dict[tuple[YAxis, XAxis], Chart] = {
    (YAxis.PLAIN, XAxis.PLAIN): Chart.PLAIN,
    (YAxis.PLAIN, XAxis.LOG): Chart.LOG_X,
    (YAxis.LOG, XAxis.PLAIN): Chart.LOG_Y,
    (YAxis.LOG, XAxis.LOG): Chart.LOG_LOG,
    (YAxis.LOGIT, XAxis.PLAIN): Chart.LOGIT,
    (YAxis.LOGIT, XAxis.LOG): Chart.LOGIT,
}


@dataclass(frozen=True, slots=True)
class Rune:
    """Pure compositional rune ``Rune(y, x, m, osc)`` — no preset catalog, no null fields."""

    y: YAxis
    x: XAxis = XAxis.PLAIN
    m: int = 1
    osc: bool = False

    def __post_init__(self) -> None:
        y_val = self.y if isinstance(self.y, YAxis) else YAxis(str(self.y).strip().lower())
        x_val = self.x if isinstance(self.x, XAxis) else XAxis(str(self.x).strip().lower())
        object.__setattr__(self, "y", y_val)
        object.__setattr__(self, "x", x_val)
        if isinstance(self.m, bool) or not isinstance(self.m, int) or self.m < 1:
            raise ValueError(f"m must be an int >= 1, got {self.m!r}")
        if not isinstance(self.osc, bool):
            raise ValueError(f"osc must be bool, got {self.osc!r}")

    @property
    def chart(self) -> Chart:
        """The Savant coordinate chart that this rune falls inside."""
        return _YX_TO_CHART[(self.y, self.x)]

    @property
    def key(self) -> str:
        """Canonical lossless string representation ``y:x:m<m>[:osc]``."""
        base = f"{self.y.value}:{self.x.value}:m{self.m}"
        return f"{base}:osc" if self.osc else base

    def __str__(self) -> str:
        return self.key

    def __add__(self, other: "Rune | RuneCombo") -> "Rune | RuneCombo":
        """Combine two runes; identical (y, x, osc) terms merge by summing ``m``."""
        if isinstance(other, Rune):
            if (self.y, self.x, self.osc) == (other.y, other.x, other.osc):
                return Rune(self.y, self.x, self.m + other.m, self.osc)
            return RuneCombo((self, other))
        if isinstance(other, RuneCombo):
            return RuneCombo((self, *other.terms))
        return NotImplemented

    @classmethod
    def parse(cls, text: str) -> "Rune":
        """Parse a canonical rune key ``y:x:m<m>[:osc]`` back into a ``Rune``."""
        parts = text.strip().lower().split(":")
        if len(parts) not in (3, 4) or not parts[2].startswith("m"):
            raise ValueError(f"Invalid rune key: {text!r}")
        y_ax = YAxis(parts[0])
        x_ax = XAxis(parts[1])
        m_val = int(parts[2][1:])
        if len(parts) == 4:
            if parts[3] != "osc":
                raise ValueError(f"Invalid rune modifier in key: {text!r}")
            osc_val = True
        else:
            osc_val = False
        return cls(y_ax, x_ax, m_val, osc_val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize rune using kebab-case keys."""
        return {
            "key": self.key,
            "chart": str(self.chart),
            "y": str(self.y),
            "x": str(self.x),
            "m": self.m,
            "osc": self.osc,
        }


@dataclass(frozen=True, slots=True)
class RuneCombo:
    """Linear combination of distinct runes (e.g. drift + oscillation, or multi-chart sum)."""

    terms: tuple[Rune, ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("RuneCombo requires at least one Rune term")
        merged: dict[tuple[YAxis, XAxis, bool], int] = {}
        for term in self.terms:
            k = (term.y, term.x, term.osc)
            merged[k] = merged.get(k, 0) + term.m
        canonical = tuple(
            Rune(y, x, m, osc)
            for (y, x, osc), m in sorted(
                merged.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value, kv[0][2])
            )
        )
        object.__setattr__(self, "terms", canonical)

    @property
    def charts(self) -> frozenset[Chart]:
        """All coordinate charts spanned by this combination."""
        return frozenset(r.chart for r in self.terms)

    @property
    def chart(self) -> Chart | None:
        """The single chart containing this combination, or None if it spans multiple charts."""
        cs = self.charts
        return next(iter(cs)) if len(cs) == 1 else None

    @property
    def key(self) -> str:
        return " + ".join(r.key for r in self.terms)

    def __str__(self) -> str:
        return self.key

    def __add__(self, other: "Rune | RuneCombo") -> "RuneCombo":
        if isinstance(other, Rune):
            return RuneCombo((*self.terms, other))
        if isinstance(other, RuneCombo):
            return RuneCombo((*self.terms, *other.terms))
        return NotImplemented

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "chart": str(self.chart) if self.chart is not None else None,
            "terms": [r.to_dict() for r in self.terms],
        }


def resolve_rune(spec: Rune | str) -> Rune:
    """Resolve a ``Rune`` or canonical rune key string ``y:x:m<m>[:osc]`` to a ``Rune``."""
    if isinstance(spec, Rune):
        return spec
    return Rune.parse(spec)


def is_nested_in(target: Rune, rival: Rune) -> bool:
    """Return True iff ``target`` is a mathematical boundary/special case of ``rival``."""
    if target == rival or target.osc != rival.osc:
        return False

    if target.osc:
        if target.x != rival.x or target.m > rival.m:
            return False
        if target.y == rival.y:
            return target.m < rival.m
        return target.y is YAxis.PLAIN and rival.y is YAxis.LOG

    if target == Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False):
        return True
    if target.y == rival.y and target.x == rival.x and target.m < rival.m:
        return True
    if (
        target.y == rival.y
        and target.x is XAxis.PLAIN
        and rival.x is XAxis.LOG
        and target.m <= rival.m
    ):
        return True
    if (
        target == Rune(YAxis.PLAIN, XAxis.LOG, 1, False)
        and rival.y is YAxis.LOG
        and rival.x is XAxis.LOG
    ):
        return True
    if target == Rune(YAxis.LOG, XAxis.PLAIN, 1, False) and rival.y is YAxis.LOGIT:
        return True
    return False


def frontier_runes() -> tuple[Rune, ...]:
    """Enumerate the compositional ``Rune(y, x, m, osc)`` search frontier."""
    out: list[Rune] = [Rune(y, x, 1, False) for y in YAxis for x in XAxis]
    out.append(Rune(YAxis.LOG, XAxis.PLAIN, 2, False))
    out.append(Rune(YAxis.PLAIN, XAxis.PLAIN, 1, True))
    out.append(Rune(YAxis.LOG, XAxis.PLAIN, 1, True))
    return tuple(out)


def rivals_for(rune: Rune) -> tuple[Rune, ...]:
    """Compute structurally confusable frontier neighbors directly from ``(y, x, m, osc)``."""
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
        if diffs == 1:
            rivals.append(cand)
            continue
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


# ---------------------------------------------------------------------------
# Stage-I Pulled-Taut String Chart views & Rune shape reader (zero magic constants)
# ---------------------------------------------------------------------------

# Standard Kass & Raftery (1995) / Burnham & Anderson evidence band: Delta-BIC <= 2
# means two shapes are indistinguishable at the data's own noise and pin budget.
_BIC_TIE_DELTA = 2.0

RUNE_TO_OBJECT: dict[Rune, str] = {
    Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False): "Linear",
    Rune(YAxis.PLAIN, XAxis.LOG, 1, False): "Log",
    Rune(YAxis.LOG, XAxis.PLAIN, 1, False): "Exponential",
    Rune(YAxis.LOG, XAxis.LOG, 1, False): "Sqrt",
    Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False): "Logistic",
    Rune(YAxis.LOGIT, XAxis.LOG, 1, False): "Hill",
}


def object_for_rune(rune: Rune, *, opposite_sign: bool = False) -> str | None:
    """Map a compositional Rune (plus component sign for ``m=2``) to its ODE Object template."""
    if rune == Rune(YAxis.LOG, XAxis.PLAIN, 2, False):
        return "Pulse" if opposite_sign else "BiExponential"
    return RUNE_TO_OBJECT.get(rune)


@dataclass(frozen=True, slots=True)
class RuneShapeMatch:
    """One compositional Rune scored on the pulled-taut continuous string by Schwarz BIC."""

    rune: Rune
    object_name: str
    chart: Chart
    string_nrmse: float
    score: float
    probability: float
    n_params: int
    params: FloatArray
    opposite_sign: bool = False


@dataclass(frozen=True, slots=True)
class WindowRune:
    """Rune shape reading on one pulled-taut variable-stroke-width feature window."""

    window_index: int
    tau_start: float
    tau_end: float
    rune: Rune
    object_name: str
    chart: Chart
    string_nrmse: float
    probability: float


@dataclass(frozen=True, slots=True)
class StringShape:
    """Complete Stage-I shape-first reading of the pulled-taut string and Tracer ride."""

    primary_rune: Rune
    primary_object: str
    primary_chart: Chart
    combo: Rune | RuneCombo
    chart_linearity: dict[Chart, float]
    matches: tuple[RuneShapeMatch, ...]
    window_runes: tuple[WindowRune, ...]
    status: str = "ok"
    contenders: tuple[str, ...] = ()
    max_stroke_width: float = 0.0
    max_swing: float = 0.0
    phase_area: float = 0.0

    @property
    def ranked_objects(self) -> tuple[str, ...]:
        """Unique ODE Object names ordered by Schwarz BIC shape score."""
        seen: list[str] = []
        for match in self.matches:
            if match.object_name not in seen:
                seen.append(match.object_name)
        return tuple(seen)


def _line_r2(xv: FloatArray, yv: FloatArray) -> float:
    """Coefficient of determination R^2 of a straight line in a coordinate chart."""
    finite = np.isfinite(xv) & np.isfinite(yv)
    if int(np.sum(finite)) < 4:
        return 0.0
    x = xv[finite]
    y = yv[finite]
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-12 or float(np.ptp(x)) <= 1e-12:
        return 0.0
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - (coef[0] + coef[1] * x)
    return float(np.clip(1.0 - float(np.sum(resid * resid)) / ss_tot, 0.0, 1.0))


def _positive_floor(v: FloatArray) -> float:
    """Smallest resolvable positive value of ``v`` (half its smallest positive entry)."""
    pos = v[v > 0.0]
    if pos.size == 0:
        return 1.0
    return max(0.5 * float(np.min(pos)), float(np.finfo(np.float64).tiny))


def chart_linearity_on_string(
    x: FloatArray,
    u: FloatArray,
) -> dict[Chart, float]:
    """Measure how straight the string ``(x, u)`` looks in each of the 5 Savant Charts.

    Log-x uses the canonical zero-preserving offset ``log1p`` (x is already normalized to
    ``[0, 1]``), and the logit view uses every point with ``p`` clipped to the open interval
    by half a sample - no hand-picked shifts or interior cut-offs.
    """
    n = max(int(x.size), 2)
    u_floor = _positive_floor(u)
    log_u = np.log(np.maximum(u, u_floor))
    log_x = np.log1p(np.maximum(x, 0.0))

    plain_r2 = _line_r2(x, u)
    log_y_r2 = _line_r2(x, log_u)
    log_x_r2 = _line_r2(log_x, u)
    log_log_r2 = _line_r2(log_x, log_u)

    u_lo = float(np.min(u))
    span = float(np.max(u)) - u_lo
    logit_r2 = 0.0
    if span > 0.0:
        p = np.clip((u - u_lo) / span, 1.0 / (2.0 * n), 1.0 - 1.0 / (2.0 * n))
        z = np.log(p / (1.0 - p))
        logit_r2 = max(_line_r2(x, z), _line_r2(log_x, z))

    return {
        Chart.PLAIN: plain_r2,
        Chart.LOG_X: log_x_r2,
        Chart.LOG_Y: log_y_r2,
        Chart.LOG_LOG: log_log_r2,
        Chart.LOGIT: logit_r2,
    }


def _ols_affine(basis: FloatArray, u: FloatArray) -> tuple[float, float]:
    design = np.column_stack([np.ones_like(basis), basis])
    coef, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coef[0]), float(coef[1])


def _best_profile_start(
    eval_fn: Callable[[FloatArray, FloatArray], FloatArray],
    candidates: list[FloatArray],
    x: FloatArray,
    u: FloatArray,
) -> FloatArray:
    best_rss = float("inf")
    best_p = candidates[0]
    for p0 in candidates:
        r = eval_fn(x, p0) - u
        rss = float(np.dot(r, r)) if np.all(np.isfinite(r)) else float("inf")
        if rss < best_rss:
            best_rss = rss
            best_p = p0
    return best_p


def _polish_on_string(
    eval_fn: Callable[[FloatArray, FloatArray], FloatArray],
    p0: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    x: FloatArray,
    u: FloatArray,
    *,
    max_nfev: int = 60,
) -> tuple[float, FloatArray]:
    start = np.clip(p0, lower + 1e-9, upper - 1e-9)

    def resid(p: FloatArray) -> FloatArray:
        r = eval_fn(x, p) - u
        return np.where(np.isfinite(r), r, 1e3)

    try:
        sol = least_squares(resid, start, bounds=(lower, upper), method="trf", max_nfev=max_nfev)
        rss = float(np.dot(sol.fun, sol.fun))
        return rss, sol.x
    except FloatingPointError:
        r0 = resid(start)
        return float(np.dot(r0, r0)), start


def _g_log(x: FloatArray, b: float) -> FloatArray:
    return x if b <= 1e-9 else np.log1p(b * x) / b


def _g_exp(x: FloatArray, k: float) -> FloatArray:
    return x if k <= 1e-9 else (1.0 - np.exp(-k * x)) / k


def _g_power(x: FloatArray, b: float, p: float) -> FloatArray:
    if b <= 1e-9:
        return x
    if abs(p) <= 1e-6:
        return np.log1p(b * x) / b
    return np.expm1(p * np.log1p(b * x)) / (b * p)


def _g_logit(x: FloatArray, r: float, mid: float) -> FloatArray:
    # 60 is the numerical saturation of exp (well below the float64 overflow at ~709).
    return 1.0 / (1.0 + np.exp(-np.clip(r * (x - mid), -60.0, 60.0)))


def _g_log_logit(x: FloatArray, n: float, mid: float) -> FloatArray:
    xs = np.maximum(x, _positive_floor(x))
    ms = max(mid, float(np.min(xs)))
    return 1.0 / (1.0 + np.exp(-np.clip(n * np.log(xs / ms), -60.0, 60.0)))


def _unit_shape(g: FloatArray) -> FloatArray:
    """Normalize a family's shape to span exactly [0, 1] on the data domain.

    This is the shape/size split made literal: the normalized shape carries the Rune, while
    amplitude and offset are the two linear parameters every family shares.
    """
    lo, hi = float(np.min(g)), float(np.max(g))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo <= 0.0:
        return np.zeros_like(g)
    return (g - lo) / (hi - lo)


def _fit_string_shapes(
    x: FloatArray,
    u: FloatArray,
    *,
    n_obs: int,
    sigma_data: float,
) -> tuple[RuneShapeMatch, ...]:
    """Score every conference Rune on the pulled-taut string segment ``(x, u)`` via Schwarz BIC.

    ``(x, u)`` are sampled uniformly along pulled-taut arc length so ``rmse_u`` is the continuous
    L^2 arc-length discrepancy (independent of grid density). Parsimony and posterior weights use
    exact Schwarz BIC with the data's own pin count ``n_obs`` and noise scale ``sigma_data`` —
    zero arbitrary penalty or temperature constants.
    """
    u_amp = max(float(np.ptp(u)), 0.1 * float(np.max(np.abs(u))), 1e-6)
    n_pts = max(int(x.size), 1)
    raw_entries: list[tuple[Rune, str, float, float, int, FloatArray, bool]] = []

    def _errs(rss: float) -> tuple[float, float]:
        rmse_u = float(np.sqrt(max(rss, 0.0) / n_pts))
        return rmse_u, rmse_u / u_amp

    # All bounds come from the normalized data domain, never from a tuned number:
    # x in [0, 1] (per-window normalized time) and u in [0, 1] (zero-preserving height scale).
    # A rate below 1/n is indistinguishable from a straight line at this resolution; a rate
    # above n is already a step. Intercepts may leave the window's u-range by one full
    # normalized amplitude, which is the entire height domain.
    u_lo, u_hi = float(np.min(u)), float(np.max(u))
    a_lo, a_hi = u_lo - 1.0, u_hi + 1.0
    b_lo, b_hi = -1.0, 1.0
    rate_lo, rate_hi = 1.0 / n_pts, float(n_pts)
    # Profile-scan resolution (a compute knob, not a verdict threshold): how many geometric
    # starts each scale parameter gets inside its data-derived bounds.
    n_starts = 4
    rates = tuple(float(v) for v in np.geomspace(rate_lo, rate_hi, n_starts))
    quartiles = (0.25, 0.5, 0.75)

    # 1. plain:plain:m1 -> Linear
    a_p, c_p = _ols_affine(x, u)
    p_plain = np.array([a_p, c_p], dtype=np.float64)
    rss_plain = float(np.sum((a_p + c_p * x - u) ** 2))
    raw_entries.append(
        (Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False), "Linear", *_errs(rss_plain), 2, p_plain, False)
    )

    # Rates are optimized in log space (positive by construction and well scaled over the
    # many decades between 1/n and n); the stored params are transformed back to data units.
    log_rate_lo, log_rate_hi = math.log(rate_lo), math.log(rate_hi)

    # 2. plain:log:m1 -> Log
    def eval_log_x(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _unit_shape(_g_log(xv, math.exp(float(p[2]))))

    cands_lx = [
        np.array([*_ols_affine(_unit_shape(_g_log(x, k)), u), math.log(k)], dtype=np.float64)
        for k in rates
    ]
    rss_lx, q_lx = _polish_on_string(
        eval_log_x,
        _best_profile_start(eval_log_x, cands_lx, x, u),
        np.array([a_lo, b_lo, log_rate_lo]),
        np.array([a_hi, b_hi, log_rate_hi]),
        x,
        u,
    )
    p_lx = q_lx.copy()
    p_lx[2] = math.exp(float(q_lx[2]))
    raw_entries.append(
        (Rune(YAxis.PLAIN, XAxis.LOG, 1, False), "Log", *_errs(rss_lx), 3, p_lx, False)
    )

    # 3. log:plain:m1 -> Exponential
    def eval_log_y(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _unit_shape(_g_exp(xv, math.exp(float(p[2]))))

    cands_ly = [
        np.array([*_ols_affine(_unit_shape(_g_exp(x, k)), u), math.log(k)], dtype=np.float64)
        for k in rates
    ]
    rss_ly, q_ly = _polish_on_string(
        eval_log_y,
        _best_profile_start(eval_log_y, cands_ly, x, u),
        np.array([a_lo, b_lo, log_rate_lo]),
        np.array([a_hi, b_hi, log_rate_hi]),
        x,
        u,
    )
    p_ly = q_ly.copy()
    p_ly[2] = math.exp(float(q_ly[2]))
    raw_entries.append(
        (Rune(YAxis.LOG, XAxis.PLAIN, 1, False), "Exponential", *_errs(rss_ly), 3, p_ly, False)
    )

    # 4. log:log:m1 -> Sqrt (power family)
    def eval_log_log(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _unit_shape(_g_power(xv, math.exp(float(p[2])), float(p[3])))

    powers = tuple(float(v) for v in np.linspace(-1.0, 1.0, n_starts))
    cands_ll = [
        np.array(
            [*_ols_affine(_unit_shape(_g_power(x, k, pv)), u), math.log(k), pv],
            dtype=np.float64,
        )
        for k in rates[:2]
        for pv in powers
    ]
    rss_ll, q_ll = _polish_on_string(
        eval_log_log,
        _best_profile_start(eval_log_log, cands_ll, x, u),
        np.array([a_lo, b_lo, log_rate_lo, -1.0]),
        np.array([a_hi, b_hi, log_rate_hi, 1.0]),
        x,
        u,
    )
    p_ll = q_ll.copy()
    p_ll[2] = math.exp(float(q_ll[2]))
    raw_entries.append(
        (Rune(YAxis.LOG, XAxis.LOG, 1, False), "Sqrt", *_errs(rss_ll), 4, p_ll, False)
    )

    # 5. logit:plain:m1 -> Logistic
    def eval_logit(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _unit_shape(_g_logit(xv, math.exp(float(p[2])), float(p[3])))

    cands_sg = [
        np.array(
            [*_ols_affine(_unit_shape(_g_logit(x, r, mid)), u), math.log(r), mid],
            dtype=np.float64,
        )
        for r in rates
        for mid in quartiles
    ]
    rss_sg, q_sg = _polish_on_string(
        eval_logit,
        _best_profile_start(eval_logit, cands_sg, x, u),
        np.array([a_lo, b_lo, log_rate_lo, 0.0]),
        np.array([a_hi, b_hi, log_rate_hi, 1.0]),
        x,
        u,
    )
    p_sg = q_sg.copy()
    p_sg[2] = math.exp(float(q_sg[2]))
    raw_entries.append(
        (Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False), "Logistic", *_errs(rss_sg), 4, p_sg, False)
    )

    # 6. logit:log:m1 -> Hill (4 params: a, b, n, mid - symmetric with 4-param Logistic)
    def eval_log_logit(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _unit_shape(_g_log_logit(xv, math.exp(float(p[2])), float(p[3])))

    cands_hl = [
        np.array(
            [*_ols_affine(_unit_shape(_g_log_logit(x, nv, mid)), u), math.log(nv), mid],
            dtype=np.float64,
        )
        for nv in rates
        for mid in quartiles
    ]
    rss_hl, q_hl = _polish_on_string(
        eval_log_logit,
        _best_profile_start(eval_log_logit, cands_hl, x, u),
        np.array([a_lo, b_lo, log_rate_lo, 0.0]),
        np.array([a_hi, b_hi, log_rate_hi, 1.0]),
        x,
        u,
    )
    p_hl = q_hl.copy()
    p_hl[2] = math.exp(float(q_hl[2]))
    raw_entries.append(
        (Rune(YAxis.LOGIT, XAxis.LOG, 1, False), "Hill", *_errs(rss_hl), 4, p_hl, False)
    )

    # 7. log:plain:m2 -> BiExponential (same sign c1*c2 >= 0) or Pulse (opposite sign c1*c2 < 0)
    def eval_two_exp(xv: FloatArray, p: FloatArray) -> FloatArray:
        k1 = math.exp(float(p[2]))
        k2 = k1 + math.exp(float(p[3]))
        return p[0] * np.exp(-k1 * xv) + p[1] * np.exp(-k2 * xv)

    two_exp_rune = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    cands_2e_same: list[FloatArray] = []
    cands_2e_opp: list[FloatArray] = []
    for k1 in rates:
        e1 = np.exp(-k1 * x)
        for dk in rates:
            e2 = np.exp(-(k1 + dk) * x)
            coef, *_ = np.linalg.lstsq(np.column_stack([e1, e2]), u, rcond=None)
            c1, c2 = float(coef[0]), float(coef[1])
            cands_2e_same.append(
                np.array([max(c1, 0.0), max(c2, 0.0), math.log(k1), math.log(dk)])
            )
            cands_2e_opp.append(
                np.array([max(c1, 0.0), min(c2, 0.0), math.log(k1), math.log(dk)])
            )

    rss_bi, q_bi = _polish_on_string(
        eval_two_exp,
        _best_profile_start(eval_two_exp, cands_2e_same, x, u),
        np.array([a_lo, 0.0, log_rate_lo, log_rate_lo]),
        np.array([a_hi, b_hi, log_rate_hi, log_rate_hi]),
        x,
        u,
    )
    p_bi = q_bi.copy()
    p_bi[2], p_bi[3] = math.exp(float(q_bi[2])), math.exp(float(q_bi[3]))
    raw_entries.append((two_exp_rune, "BiExponential", *_errs(rss_bi), 4, p_bi, False))

    rss_pu, q_pu = _polish_on_string(
        eval_two_exp,
        _best_profile_start(eval_two_exp, cands_2e_opp, x, u),
        np.array([a_lo, b_lo, log_rate_lo, log_rate_lo]),
        np.array([a_hi, 0.0, log_rate_hi, log_rate_hi]),
        x,
        u,
    )
    p_pu = q_pu.copy()
    p_pu[2], p_pu[3] = math.exp(float(q_pu[2])), math.exp(float(q_pu[3]))
    raw_entries.append((two_exp_rune, "Pulse", *_errs(rss_pu), 4, p_pu, True))

    # Exact Schwarz BIC on the continuous pulled-taut string using data-derived noise & pin budget.
    n_eff = max(int(n_obs), 2)
    log_n = math.log(n_eff)
    min_rmse = min(entry[2] for entry in raw_entries)
    eps_floor = math.sqrt(float(np.finfo(np.float64).eps))
    sigma_scale = max(float(sigma_data), float(min_rmse), eps_floor)

    scored = [
        (
            rune,
            obj_name,
            nrmse,
            n_eff * (rmse_u / sigma_scale) ** 2 + n_params * log_n,
            n_params,
            params,
            opp,
        )
        for rune, obj_name, rmse_u, nrmse, n_params, params, opp in raw_entries
    ]
    scored.sort(key=lambda item: (item[3], item[2]))

    # Exact Schwarz BIC posterior weights: w_i proportional to exp(-0.5 * Delta_BIC_i).
    scores = np.array([item[3] for item in scored], dtype=np.float64)
    delta_bic = scores - float(scores[0])
    raw_probs = np.exp(-0.5 * np.clip(delta_bic, 0.0, 100.0))
    probs = raw_probs / max(float(np.sum(raw_probs)), 1e-12)

    return tuple(
        RuneShapeMatch(
            rune=rune,
            object_name=obj_name,
            chart=rune.chart,
            string_nrmse=nrmse,
            score=score,
            probability=float(prob),
            n_params=n_params,
            params=params,
            opposite_sign=opp,
        )
        for (rune, obj_name, nrmse, score, n_params, params, opp), prob in zip(
            scored, probs, strict=True
        )
    )


def _sample_string_window(
    curve: "Curve",
    tau_start: float,
    tau_end: float,
) -> tuple[FloatArray, FloatArray, int]:
    """Dense uniform-time samples of the continuous string on ``[tau_start, tau_end]``.

    Reads ``curve.time`` / ``curve.height`` (the fitted string, never the raw jagged dots),
    reparameterizes the window to ``x in [0, 1]``, and counts how many pins fall inside for
    the exact BIC sample size ``n_obs``. Uniform in normalized time keeps each family in its
    own natural independent variable, so e.g. an exponential is exactly linear in the log-y
    Chart instead of being distorted by arc-length clustering near steep flanks.
    """
    ts = float(np.clip(tau_start, 0.0, 1.0))
    te = float(np.clip(tau_end, ts, 1.0))
    n_arc = int(curve.time.size)
    tau_q = np.linspace(ts, te, n_arc, dtype=np.float64)
    u_q = np.interp(tau_q, curve.time, curve.height)
    span = max(float(tau_q[-1] - tau_q[0]), 1e-9)
    x_q = (tau_q - float(tau_q[0])) / span
    n_in = int(np.sum((curve.trace.tau >= ts - 1e-9) & (curve.trace.tau <= te + 1e-9)))
    return x_q, u_q, max(n_in, 2)


def _effective_noise_scale(curve: "Curve") -> float:
    """Data-derived noise scale in normalized ``u`` units (zero free constants).

    Uses exact replicate SD when replicates exist; otherwise ``min(noise, rmse)`` so noisy curves
    retain their empirical noise floor while noiseless sparse curves aren't penalized by curvature
    pseudo-residuals.
    """
    if curve.trace.replicate_var is not None and curve.trace.replicate_var > 0.0:
        return float(curve.noise)
    return float(min(curve.noise, curve.rmse))


def read_string_shape(curve: "Curve") -> StringShape:
    """Stage I: read Charts, Runes, and shape confidence set from the pulled-taut string & Ride."""
    sigma_data = _effective_noise_scale(curve)
    x_full, u_full, n_full = _sample_string_window(curve, 0.0, 1.0)
    linearity = chart_linearity_on_string(x_full, u_full)
    matches = _fit_string_shapes(x_full, u_full, n_obs=n_full, sigma_data=sigma_data)
    top = matches[0]

    min_bic = top.score
    contenders = tuple(
        m.object_name for m in matches if (m.score - min_bic) <= _BIC_TIE_DELTA
    )
    status = "underdetermined" if len(contenders) > 1 else "ok"

    windows = curve.ride.hot_windows() or ((0.0, 1.0),)
    win_runes: list[WindowRune] = []
    for idx, (w0, w1) in enumerate(windows):
        if w0 <= 0.0 and w1 >= 1.0:
            best_w = top
        else:
            xw, uw, nw = _sample_string_window(curve, w0, w1)
            best_w = _fit_string_shapes(xw, uw, n_obs=nw, sigma_data=sigma_data)[0]
        win_runes.append(
            WindowRune(
                window_index=idx,
                tau_start=float(w0),
                tau_end=float(w1),
                rune=best_w.rune,
                object_name=best_w.object_name,
                chart=best_w.chart,
                string_nrmse=best_w.string_nrmse,
                probability=best_w.probability,
            )
        )

    distinct = list(dict.fromkeys(wr.rune for wr in win_runes))
    if len(distinct) == 1:
        combo: Rune | RuneCombo = top.rune
    else:
        combo = RuneCombo(tuple(distinct))

    max_stroke = float(np.max(curve.ride.stroke_width)) if curve.ride.stroke_width.size else 0.0
    max_swing = float(np.max(curve.ride.swing)) if curve.ride.swing.size else 0.0

    return StringShape(
        primary_rune=top.rune,
        primary_object=top.object_name,
        primary_chart=top.chart,
        combo=combo,
        chart_linearity=linearity,
        matches=matches,
        window_runes=tuple(win_runes),
        status=status,
        contenders=contenders,
        max_stroke_width=max_stroke,
        max_swing=max_swing,
        phase_area=float(curve.phase_area),
    )


__all__ = [
    "Chart",
    "RUNE_TO_OBJECT",
    "Rune",
    "RuneCombo",
    "RuneShapeMatch",
    "StringShape",
    "WindowRune",
    "XAxis",
    "YAxis",
    "chart_linearity_on_string",
    "frontier_runes",
    "is_nested_in",
    "object_for_rune",
    "read_string_shape",
    "resolve_rune",
    "rivals_for",
]
