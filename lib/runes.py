"""Compositional Chart + Rune grammar and string-first shape discovery.

Retrofit reads *shape* first on the continuous cubic B-spline string (never on raw jagged dots),
and fits mechanistic ODE parameters afterward using the string as guide and the dots as anchors:

1. ``Chart`` — 5 linearizing coordinate views (``plain``, ``log-x``, ``log-y``, ``log-log``,
   ``logit``) in which elementary curve shapes straighten out.
2. ``Rune(y, x, m, osc)`` and ``RuneCombo`` — pure compositional shape grammar; each rune maps
   to an ODE mechanism template (e.g. ``log:plain:m2`` with opposite signs -> ``Pulse``, same
   signs -> ``BiExponential``; ``logit:plain:m1`` -> ``Logistic``; ``logit:log:m1`` -> ``Hill``).
3. ``read_string_shape(curve)`` — views the continuous string in all 5 charts, fits compositional
   rune shapes directly on the string (global + per Ruler hot window), and proposes ranked ODE
   structures + ``RuneCombo`` even from 6 sparse pins ("right until proven wrong").
"""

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
# String-first Chart views & Rune shape reader (never touches raw jagged dots)
# ---------------------------------------------------------------------------

_STRING_SAMPLES = 48
_PARSIMONY_PER_PARAM = 0.0025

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
    """One compositional Rune fitted directly to the continuous cubic B-spline string."""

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
    """Rune shape reading on one Ruler feature window of the continuous string."""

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
    """Complete shape-first reading of the continuous string across Charts and Runes."""

    primary_rune: Rune
    primary_object: str
    primary_chart: Chart
    combo: Rune | RuneCombo
    chart_linearity: dict[Chart, float]
    matches: tuple[RuneShapeMatch, ...]
    window_runes: tuple[WindowRune, ...]

    @property
    def ranked_objects(self) -> tuple[str, ...]:
        """Unique ODE Object names ordered by string shape match score."""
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


def chart_linearity_on_string(
    x: FloatArray,
    u: FloatArray,
) -> dict[Chart, float]:
    """Measure how straight the string ``(x, u)`` looks in each of the 5 Savant Charts."""
    u_pos = np.maximum(u, 1e-4)
    log_u = np.log(u_pos)

    plain_r2 = _line_r2(x, u)
    log_y_r2 = _line_r2(x, log_u)

    log_x_r2 = max(_line_r2(np.log(x + shift), u) for shift in (0.01, 0.05, 0.2))
    log_log_r2 = max(_line_r2(np.log(x + shift), log_u) for shift in (0.01, 0.05, 0.2))

    u_lo = float(np.min(u))
    u_hi = float(np.max(u))
    span = u_hi - u_lo
    logit_r2 = 0.0
    if span > 1e-6:
        p = (u - u_lo) / span
        interior = (p >= 0.06) & (p <= 0.94)
        if int(np.sum(interior)) >= 5:
            z = np.log(p[interior] / (1.0 - p[interior]))
            logit_r2 = max(
                _line_r2(x[interior], z),
                _line_r2(np.log(x[interior] + 0.02), z),
            )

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
    return 1.0 / (1.0 + np.exp(-np.clip(r * (x - mid), -60.0, 60.0)))


def _g_log_logit(x: FloatArray, n: float, mid: float, c: float) -> FloatArray:
    xs = np.maximum(x + c, 1e-12)
    ms = max(mid + c, 1e-12)
    return 1.0 / (1.0 + np.exp(-np.clip(n * np.log(xs / ms), -60.0, 60.0)))


def _fit_string_shapes(x: FloatArray, u: FloatArray) -> tuple[RuneShapeMatch, ...]:
    """Fit every conference Rune shape directly to the smooth string segment ``(x, u)``."""
    u_amp = max(float(np.ptp(u)), 0.1 * float(np.max(np.abs(u))), 1e-6)
    n_pts = max(int(x.size), 1)
    raw_entries: list[tuple[Rune, str, float, int, FloatArray, bool]] = []

    def _nrmse(rss: float) -> float:
        return float(np.sqrt(max(rss, 0.0) / n_pts) / u_amp)

    # 1. plain:plain:m1 -> Linear
    a_p, c_p = _ols_affine(x, u)
    p_plain = np.array([a_p, c_p], dtype=np.float64)
    rss_plain = float(np.sum((a_p + c_p * x - u) ** 2))
    raw_entries.append(
        (Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False), "Linear", _nrmse(rss_plain), 2, p_plain, False)
    )

    # 2. plain:log:m1 -> Log
    def eval_log_x(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _g_log(xv, max(float(p[2]), 1e-9))

    cands_lx = [
        np.array([*_ols_affine(_g_log(x, b), u), b], dtype=np.float64)
        for b in (0.5, 4.0, 25.0, 200.0)
    ]
    rss_lx, p_lx = _polish_on_string(
        eval_log_x,
        _best_profile_start(eval_log_x, cands_lx, x, u),
        np.array([-5.0, -1e4, 1e-6]),
        np.array([5.0, 1e4, 1e4]),
        x,
        u,
    )
    raw_entries.append(
        (Rune(YAxis.PLAIN, XAxis.LOG, 1, False), "Log", _nrmse(rss_lx), 3, p_lx, False)
    )

    # 3. log:plain:m1 -> Exponential
    def eval_log_y(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _g_exp(xv, max(float(p[2]), 1e-9))

    cands_ly = [
        np.array([*_ols_affine(_g_exp(x, k), u), k], dtype=np.float64)
        for k in (0.5, 3.0, 10.0, 30.0)
    ]
    rss_ly, p_ly = _polish_on_string(
        eval_log_y,
        _best_profile_start(eval_log_y, cands_ly, x, u),
        np.array([-5.0, -1e3, 1e-6]),
        np.array([5.0, 1e3, 150.0]),
        x,
        u,
    )
    raw_entries.append(
        (Rune(YAxis.LOG, XAxis.PLAIN, 1, False), "Exponential", _nrmse(rss_ly), 3, p_ly, False)
    )

    # 4. log:log:m1 -> Sqrt (power family)
    def eval_log_log(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _g_power(xv, max(float(p[2]), 1e-9), float(p[3]))

    cands_ll = [
        np.array([*_ols_affine(_g_power(x, b, pv), u), b, pv], dtype=np.float64)
        for b in (1.0, 20.0, 400.0)
        for pv in (-0.5, 0.25, 0.5, 0.75)
    ]
    rss_ll, p_ll = _polish_on_string(
        eval_log_log,
        _best_profile_start(eval_log_log, cands_ll, x, u),
        np.array([-5.0, -1e4, 1e-6, -1.5]),
        np.array([5.0, 1e4, 1e5, 0.95]),
        x,
        u,
    )
    raw_entries.append(
        (Rune(YAxis.LOG, XAxis.LOG, 1, False), "Sqrt", _nrmse(rss_ll), 4, p_ll, False)
    )

    # 5. logit:plain:m1 -> Logistic
    def eval_logit(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _g_logit(xv, float(p[2]), float(p[3]))

    cands_sg = [
        np.array([*_ols_affine(_g_logit(x, r, mid), u), r, mid], dtype=np.float64)
        for r in (6.0, 18.0)
        for mid in (0.25, 0.5, 0.75)
    ]
    rss_sg, p_sg = _polish_on_string(
        eval_logit,
        _best_profile_start(eval_logit, cands_sg, x, u),
        np.array([-5.0, -10.0, 0.5, -1.5]),
        np.array([5.0, 10.0, 300.0, 2.5]),
        x,
        u,
    )
    raw_entries.append(
        (Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False), "Logistic", _nrmse(rss_sg), 4, p_sg, False)
    )

    # 6. logit:log:m1 -> Hill
    def eval_log_logit(xv: FloatArray, p: FloatArray) -> FloatArray:
        return p[0] + p[1] * _g_log_logit(xv, float(p[2]), float(p[3]), float(p[4]))

    cands_hl = [
        np.array([*_ols_affine(_g_log_logit(x, nv, mid, c0), u), nv, mid, c0], dtype=np.float64)
        for nv in (2.0, 5.0, 12.0)
        for mid in (0.25, 0.5, 0.75)
        for c0 in (0.0, 0.2)
    ]
    rss_hl, p_hl = _polish_on_string(
        eval_log_logit,
        _best_profile_start(eval_log_logit, cands_hl, x, u),
        np.array([-5.0, -10.0, 1.0, 0.02, 0.0]),
        np.array([5.0, 10.0, 30.0, 2.0, 5.0]),
        x,
        u,
    )
    raw_entries.append(
        (Rune(YAxis.LOGIT, XAxis.LOG, 1, False), "Hill", _nrmse(rss_hl), 5, p_hl, False)
    )

    # 7. log:plain:m2 -> BiExponential (same sign c1*c2 >= 0) or Pulse (opposite sign c1*c2 < 0)
    def eval_two_exp(xv: FloatArray, p: FloatArray) -> FloatArray:
        k1 = float(p[2])
        k2 = k1 + float(p[3])
        return p[0] * np.exp(-k1 * xv) + p[1] * np.exp(-k2 * xv)

    two_exp_rune = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    cands_2e_same: list[FloatArray] = []
    cands_2e_opp: list[FloatArray] = []
    for k1 in (0.3, 1.5, 5.0):
        e1 = np.exp(-k1 * x)
        for dk in (1.5, 6.0, 20.0):
            e2 = np.exp(-(k1 + dk) * x)
            coef, *_ = np.linalg.lstsq(np.column_stack([e1, e2]), u, rcond=None)
            c1, c2 = float(coef[0]), float(coef[1])
            cands_2e_same.append(np.array([max(c1, 1e-3), max(c2, 1e-3), k1, dk], dtype=np.float64))
            cands_2e_opp.append(np.array([max(c1, 1e-3), min(c2, -1e-3), k1, dk], dtype=np.float64))

    rss_bi, p_bi = _polish_on_string(
        eval_two_exp,
        _best_profile_start(eval_two_exp, cands_2e_same, x, u),
        np.array([0.0, 0.0, 0.0, 0.2]),
        np.array([50.0, 50.0, 60.0, 400.0]),
        x,
        u,
    )
    raw_entries.append((two_exp_rune, "BiExponential", _nrmse(rss_bi), 4, p_bi, False))

    rss_pu, p_pu = _polish_on_string(
        eval_two_exp,
        _best_profile_start(eval_two_exp, cands_2e_opp, x, u),
        np.array([0.0, -50.0, 0.0, 0.2]),
        np.array([50.0, 0.0, 60.0, 400.0]),
        x,
        u,
    )
    raw_entries.append((two_exp_rune, "Pulse", _nrmse(rss_pu), 4, p_pu, True))

    scored = [
        (
            rune,
            obj_name,
            nrmse,
            nrmse + _PARSIMONY_PER_PARAM * max(n_params - 2, 0),
            n_params,
            params,
            opp,
        )
        for rune, obj_name, nrmse, n_params, params, opp in raw_entries
    ]
    scored.sort(key=lambda item: (item[3], item[2]))

    # Softmax over negative scores with temperature scaled to string fidelity.
    scores = np.array([item[3] for item in scored], dtype=np.float64)
    temp = max(float(scores[0]), 0.015)
    logits = -np.clip((scores - scores[0]) / temp, 0.0, 50.0)
    raw_probs = np.exp(logits)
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
    n_samples: int = _STRING_SAMPLES,
) -> tuple[FloatArray, FloatArray]:
    """Sample ``n_samples`` evenly spaced points along the continuous string on [tau_start, end]."""
    ts = float(np.clip(tau_start, 0.0, 0.99))
    te = float(np.clip(tau_end, ts + 1e-4, 1.0))
    tau_q = np.linspace(ts, te, n_samples, dtype=np.float64)
    u_q = np.interp(tau_q, curve.time, curve.height)
    x_q = (tau_q - ts) / max(te - ts, 1e-9)
    return x_q, u_q


def read_string_shape(curve: "Curve") -> StringShape:
    """Read Charts, Runes, and proposed ODE structures directly from the continuous string."""
    x_full, u_full = _sample_string_window(curve, 0.0, 1.0)
    linearity = chart_linearity_on_string(x_full, u_full)
    matches = _fit_string_shapes(x_full, u_full)
    top = matches[0]

    windows = curve.ride.hot_windows() or ((0.0, 1.0),)
    win_runes: list[WindowRune] = []
    for idx, (w0, w1) in enumerate(windows):
        if w0 <= 0.02 and w1 >= 0.98:
            best_w = top
        else:
            xw, uw = _sample_string_window(curve, w0, w1)
            best_w = _fit_string_shapes(xw, uw)[0]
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

    return StringShape(
        primary_rune=top.rune,
        primary_object=top.object_name,
        primary_chart=top.chart,
        combo=combo,
        chart_linearity=linearity,
        matches=matches,
        window_runes=tuple(win_runes),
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
