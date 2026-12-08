"""Compositional window labeler: the answer key comes from AICc model comparison.

For a window on a sample whose true ``Rune(y, x, m, osc)`` is known (evidence log E-003 C1):

1. Fit the target rune and each structurally confusable rival directly on raw observations.
2. Score each fit with small-sample AICc.
3. Label the window:
   - ``invalid``: the target rune does not fit within the noise (misfit), or a rival beats it
     by at least ``delta``;
   - ``underdetermined``: too few observations to evaluate every rival, or the margin is
     within ``delta``;
   - ``rune``: the target rune fits and beats every rival by at least the required margin
     (``0`` for nested supersets by parsimony, ``delta`` for non-nested rivals).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import least_squares

from lib.types import FloatArray, TraceData
from src.gen.labeler.families import Form, build_form, rivals_for
from src.gen.types import Chart, Rune, XAxis, YAxis, is_nested_in, resolve_rune


class WindowLabel(StrEnum):
    RUNE = "rune"
    UNDERDETERMINED = "underdetermined"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class Fit:
    """Internal labeler score record for one rune fitted to one window of dots."""

    rune: Rune
    form: str
    n_obs: int
    n_params: int
    n_size: int
    rss: float
    aicc: float
    params: FloatArray

    @property
    def size_params(self) -> FloatArray:
        """Unconstrained linear size parameters solved by OLS."""
        return self.params[: self.n_size]

    @property
    def shape_params(self) -> FloatArray:
        """Dimensionless shape parameters."""
        return self.params[self.n_size :]


@dataclass(frozen=True, slots=True)
class FactorConfidence:
    """AICc confidence set projected onto each factor of ``Rune(y, x, m, osc)``."""

    runes: tuple[Rune, ...]
    charts: frozenset[Chart]
    y_axes: frozenset[YAxis]
    x_axes: frozenset[XAxis]
    m_values: frozenset[int]
    osc_values: frozenset[bool]


@dataclass(frozen=True, slots=True)
class LabeledWindow:
    """Answer-key verdict for one window, with every competitor's score."""

    tau_start: float
    tau_end: float
    n_obs: int
    target_rune: Rune
    label: WindowLabel
    reason: str
    margin: float
    fits: tuple[Fit, ...]

    @property
    def width(self) -> float:
        return self.tau_end - self.tau_start


def observations(trace: TraceData) -> tuple[FloatArray, FloatArray]:
    """Return raw (tau, u) pairs with replicates flattened; fits never see the smoothed path."""
    u_raw = trace.scale.to_u(np.asarray(trace.y_raw, dtype=np.float64))
    if u_raw.ndim == 1:
        u_raw = u_raw[:, None]
    tau_rep = np.repeat(trace.tau[:, None], u_raw.shape[1], axis=1)
    finite = np.isfinite(u_raw)
    return tau_rep[finite].astype(np.float64), u_raw[finite].astype(np.float64)


def aicc(rss: float, n_obs: int, n_params: int, var_floor: float) -> float:
    """Gaussian AICc counting the noise variance as a parameter; inf when undefined (n <= k+1)."""
    k = n_params + 1
    if n_obs - k - 1 <= 0:
        return float("inf")
    mse = max(rss / n_obs, var_floor)
    return float(n_obs * np.log(mse) + 2.0 * k + (2.0 * k * (k + 1.0)) / (n_obs - k - 1))


def _fit_form(
    form: Form,
    x: FloatArray,
    u: FloatArray,
    warm: FloatArray | None = None,
) -> tuple[float, FloatArray]:
    """Multi-start bounded least squares; ``warm`` (if given) is tried first."""
    starts: list[FloatArray] = []
    if warm is not None:
        starts.append(warm)
    starts.extend(form.starts(x, u))

    upper = form.upper_for(int(x.size))
    best_rss = float("inf")
    best_p = form.lower.copy()
    for p0 in starts:
        p0 = np.clip(p0, form.lower + 1e-9, upper - 1e-9)

        def resid(p: FloatArray, form: Form = form) -> FloatArray:
            r = form.evaluate(x, p) - u
            return np.where(np.isfinite(r), r, 1e3)

        try:
            sol = least_squares(resid, p0, bounds=(form.lower, upper), method="trf", max_nfev=400)
        except FloatingPointError:
            continue
        rss = float(np.sum(sol.fun * sol.fun))
        if rss < best_rss:
            best_rss, best_p = rss, sol.x
    return best_rss, best_p


def fit_rune(
    rune_spec: Rune | str,
    x: FloatArray,
    u: FloatArray,
    var_floor: float,
    *,
    warm: FloatArray | None = None,
) -> Fit:
    """Fit ``Rune(y, x, m, osc)`` on window-local time ``x`` and return its score record."""
    rune = resolve_rune(rune_spec)
    form = build_form(rune)
    rss, p = _fit_form(form, x, u, warm)
    score = aicc(rss, int(x.size), form.n_params, var_floor)
    return Fit(rune, form.name, int(x.size), form.n_params, form.n_size, rss, score, p)


def factor_confidence_sets(fits: Sequence[Fit], *, delta: float = 4.0) -> FactorConfidence:
    """Return all unrejected runes (within ``delta`` AICc of best) and per-factor projections."""
    finite = [f for f in fits if np.isfinite(f.aicc)]
    if not finite:
        return FactorConfidence((), frozenset(), frozenset(), frozenset(), frozenset(), frozenset())
    best = min(f.aicc for f in finite)
    kept = tuple(f.rune for f in finite if f.aicc <= best + delta)
    return FactorConfidence(
        runes=kept,
        charts=frozenset(r.chart for r in kept),
        y_axes=frozenset(r.y for r in kept),
        x_axes=frozenset(r.x for r in kept),
        m_values=frozenset(r.m for r in kept),
        osc_values=frozenset(r.osc for r in kept),
    )


def required_margin(target: Rune | str, rival: Rune | str, delta: float) -> float:
    """AICc margin target must reach against rival: 0 when nested (parsimony), else ``delta``."""
    return 0.0 if is_nested_in(resolve_rune(target), resolve_rune(rival)) else delta


def verdict_from_margins(
    target: Rune | str,
    margins: dict[Rune, float],
    delta: float,
) -> WindowLabel:
    """Three-way verdict from per-rival margins (rival AICc minus target AICc).

    A rival that wins by ``delta`` makes the target INVALID only when the rival is *not*
    nested in the target. When a simpler nested rival wins, the extra parameters of the
    target are merely unsupported by the data (the target still contains the rival as a
    special case), so the honest verdict is UNDERDETERMINED, not INVALID.
    """
    t_rune = resolve_rune(target)
    if any(not np.isfinite(m) for m in margins.values()):
        return WindowLabel.UNDERDETERMINED
    beaten = tuple(r for r, m in margins.items() if m <= -delta)
    if any(not is_nested_in(r, t_rune) for r in beaten):
        return WindowLabel.INVALID
    if beaten:
        return WindowLabel.UNDERDETERMINED
    if all(m >= required_margin(t_rune, r, delta) for r, m in margins.items()):
        return WindowLabel.RUNE
    return WindowLabel.UNDERDETERMINED


def label_window(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    target: Rune | str,
    tau_start: float,
    tau_end: float,
    *,
    noise: float,
    neighbors: Sequence[Rune | str] | None = None,
    delta: float = 4.0,
    misfit_chi2: float = 3.0,
) -> LabeledWindow:
    """Label one window on raw observations against the target's confusable rivals."""
    target_rune = resolve_rune(target)
    rivals = (
        tuple(resolve_rune(r) for r in neighbors)
        if neighbors is not None
        else rivals_for(target_rune)
    )
    mask = (tau_obs >= tau_start - 1e-12) & (tau_obs <= tau_end + 1e-12)
    n = int(np.sum(mask))
    span = max(tau_end - tau_start, 1e-9)
    x = (tau_obs[mask] - tau_start) / span
    u = u_obs[mask]
    sigma2 = max(noise * noise, 1e-8)
    var_floor = 0.1 * sigma2

    def verdict(label: WindowLabel, reason: str, margin: float, fits: tuple[Fit, ...]):
        return LabeledWindow(tau_start, tau_end, n, target_rune, label, reason, margin, fits)

    if n < 3:
        return verdict(WindowLabel.UNDERDETERMINED, "too-few-dots", float("nan"), ())

    t_fit = fit_rune(target_rune, x, u, var_floor)
    rival_fits = tuple(fit_rune(r, x, u, var_floor) for r in rivals)
    fits = (t_fit, *rival_fits)

    if not np.isfinite(t_fit.aicc):
        return verdict(WindowLabel.UNDERDETERMINED, "target-not-evaluable", float("nan"), fits)

    if any(not np.isfinite(f.aicc) for f in rival_fits):
        return verdict(WindowLabel.UNDERDETERMINED, "rival-not-evaluable", float("nan"), fits)

    dof = max(n - t_fit.n_params, 1)
    if t_fit.rss / (dof * sigma2) > misfit_chi2:
        return verdict(WindowLabel.INVALID, "target-misfit", float("nan"), fits)

    margins = {f.rune: float(f.aicc - t_fit.aicc) for f in rival_fits}
    margin = min(margins.values()) if margins else float("inf")
    label = verdict_from_margins(target_rune, margins, delta)
    reason = {
        WindowLabel.RUNE: "target-wins",
        WindowLabel.INVALID: "rival-wins",
        WindowLabel.UNDERDETERMINED: "too-close",
    }[label]
    return verdict(label, reason, margin, fits)


def candidate_windows(tau_obs: FloatArray, *, min_dots: int = 5) -> list[tuple[float, float]]:
    """Enumerate windows whose edges sit midway between distinct observation times."""
    t = np.unique(tau_obs)
    lo_edges = np.concatenate([[t[0]], 0.5 * (t[:-1] + t[1:])])
    hi_edges = np.concatenate([0.5 * (t[:-1] + t[1:]), [t[-1]]])
    out: list[tuple[float, float]] = []
    for i in range(t.size):
        for j in range(i + min_dots - 1, t.size):
            out.append((float(lo_edges[i]), float(hi_edges[j])))
    return out


def label_all_windows(
    trace: TraceData,
    target: Rune | str,
    *,
    noise: float,
    min_dots: int = 5,
    delta: float = 4.0,
    neighbors: Sequence[Rune | str] | None = None,
) -> list[LabeledWindow]:
    """Label every candidate window of a trace (the full answer key for one worksheet)."""
    tau_obs, u_obs = observations(trace)
    return [
        label_window(tau_obs, u_obs, target, a, b, noise=noise, neighbors=neighbors, delta=delta)
        for a, b in candidate_windows(tau_obs, min_dots=min_dots)
    ]


def minimal_rune_window(windows: Sequence[LabeledWindow]) -> LabeledWindow | None:
    """Return the narrowest window labeled RUNE (ties: larger margin), or None."""
    hits = [w for w in windows if w.label is WindowLabel.RUNE]
    if not hits:
        return None
    return min(hits, key=lambda w: (w.width, -w.margin))
