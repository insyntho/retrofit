"""Rune-agnostic window labeler: the answer key comes from model comparison, not shape rules.

For a window on a sample whose true rune is known (evidence log E-003 C1):

1. Fit the true rune and each confusable neighbor to the raw observations inside the window.
2. Score each fit with small-sample AICc.
3. Label the window:
   - ``invalid``: the true rune does not fit within the noise (misfit), or a neighbor beats it
     by at least ``delta``;
   - ``underdetermined``: too few observations to evaluate every competitor, or the margin is
     within ``delta``;
   - ``type``: the true rune fits and beats every neighbor by at least ``delta``.

The minimal box is the smallest window labeled ``type``. Window edges only matter where an
observation enters or leaves, so candidate windows are enumerated over observation indices.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import least_squares

from lib.types import FloatArray, TraceData
from src.gen.labeler.families import FAMILIES, NESTED_IN, Form
from src.gen.recipes import CONFUSABLE_NEIGHBORS
from src.gen.types import RUNE_TO_ALIAS, Rune, ShapeType, resolve_rune


class WindowLabel(StrEnum):
    TYPE = "type"
    UNDERDETERMINED = "underdetermined"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class RuneFit:
    """Measured analytic fit of one rune on one window, split into linear size & shape."""

    rune: Rune
    form: str
    n_obs: int
    n_params: int
    n_size: int
    rss: float
    aicc: float
    params: FloatArray

    @property
    def shape_type(self) -> ShapeType:
        """Legacy ShapeType alias for this fit's rune."""
        return RUNE_TO_ALIAS[self.rune]

    @property
    def size_params(self) -> FloatArray:
        """Linear size parameters (offset/amplitude, component amplitudes, or wave A/B)."""
        return self.params[: self.n_size]

    @property
    def shape_params(self) -> FloatArray:
        """Dimensionless shape parameters (rate, power, steepness, damping/frequency, shift)."""
        return self.params[self.n_size :]


# Transition alias for legacy callers.
TypeFit = RuneFit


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
    fits: tuple[RuneFit, ...]

    @property
    def target(self) -> ShapeType:
        """Legacy ShapeType alias for target_rune."""
        return RUNE_TO_ALIAS[self.target_rune]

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
    starts: list[tuple[FloatArray, int]] = []
    if warm is not None:
        starts.append((warm, 400))
    default_budget = 60 if (warm is not None and form.expensive) else 400
    starts.extend((p0, default_budget) for p0 in form.starts(x, u))

    upper = form.upper_for(int(x.size))
    best_rss = float("inf")
    best_p = form.lower.copy()
    for p0, budget in starts:
        p0 = np.clip(p0, form.lower + 1e-9, upper - 1e-9)

        def resid(p: FloatArray, form: Form = form) -> FloatArray:
            r = form.evaluate(x, p) - u
            return np.where(np.isfinite(r), r, 1e3)

        try:
            sol = least_squares(
                resid, p0, bounds=(form.lower, upper), method="trf", max_nfev=budget
            )
        except FloatingPointError:
            continue
        rss = float(np.sum(sol.fun * sol.fun))
        if rss < best_rss:
            best_rss, best_p = rss, sol.x
    return best_rss, best_p


def fit_rune(
    rune_spec: Rune | ShapeType | str,
    x: FloatArray,
    u: FloatArray,
    var_floor: float,
    *,
    warm: dict[str, FloatArray] | None = None,
) -> RuneFit:
    """Fit every form of a rune on time x and keep the lowest-AICc form.

    ``warm`` maps form name -> parameters from a previous fit in the same coordinates.
    """
    rune = resolve_rune(rune_spec)
    best: RuneFit | None = None
    for form in FAMILIES[rune]:
        rss, p = _fit_form(form, x, u, None if warm is None else warm.get(form.name))
        score = aicc(rss, x.size, form.n_params, var_floor)
        cand = RuneFit(rune, form.name, int(x.size), form.n_params, form.n_size, rss, score, p)
        if best is None or (cand.aicc, cand.rss) < (best.aicc, best.rss):
            best = cand
    assert best is not None
    return best


# Transition alias for legacy callers.
fit_type = fit_rune


def label_window(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    target: Rune | ShapeType | str,
    tau_start: float,
    tau_end: float,
    *,
    noise: float,
    neighbors: Sequence[Rune | ShapeType | str] | None = None,
    delta: float = 4.0,
    misfit_chi2: float = 3.0,
) -> LabeledWindow:
    """Label one window on raw observations against the target's confusable neighbors.

    ``noise`` is the observation standard deviation in normalized units (the generator knows
    it). ``delta`` is the AICc margin; it is a convention, not a theorem (evidence log E-001 C3).
    """
    target_rune = resolve_rune(target)
    rivals = (
        tuple(resolve_rune(r) for r in neighbors)
        if neighbors is not None
        else CONFUSABLE_NEIGHBORS[target_rune]
    )
    mask = (tau_obs >= tau_start - 1e-12) & (tau_obs <= tau_end + 1e-12)
    n = int(np.sum(mask))
    span = max(tau_end - tau_start, 1e-9)
    x = (tau_obs[mask] - tau_start) / span
    u = u_obs[mask]
    sigma2 = max(noise * noise, 1e-8)
    var_floor = 0.1 * sigma2

    def verdict(label: WindowLabel, reason: str, margin: float, fits: tuple[TypeFit, ...]):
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
        WindowLabel.TYPE: "target-wins",
        WindowLabel.INVALID: "rival-wins",
        WindowLabel.UNDERDETERMINED: "too-close",
    }[label]
    return verdict(label, reason, margin, fits)


def required_margin(
    target: Rune | ShapeType | str,
    rival: Rune | ShapeType | str,
    delta: float,
) -> float:
    """AICc margin the target must reach against this rival to count as TYPE.

    ``delta`` for non-nested rivals; 0 (parsimony) when the rival contains the target as a
    special or limiting case, because then the margin is capped near 2 (Arnold 2010).
    """
    t_rune = resolve_rune(target)
    r_rune = resolve_rune(rival)
    return 0.0 if r_rune in NESTED_IN.get(t_rune, frozenset()) else delta


def verdict_from_margins(
    target: Rune | ShapeType | str,
    margins: dict[Rune, float],
    delta: float,
) -> WindowLabel:
    """Three-way verdict from per-rival margins (rival AICc minus target AICc)."""
    t_rune = resolve_rune(target)
    if any(not np.isfinite(m) for m in margins.values()):
        return WindowLabel.UNDERDETERMINED
    if any(m <= -delta for m in margins.values()):
        return WindowLabel.INVALID
    if all(m >= required_margin(t_rune, r, delta) for r, m in margins.items()):
        return WindowLabel.TYPE
    return WindowLabel.UNDERDETERMINED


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
    target: Rune | ShapeType | str,
    *,
    noise: float,
    min_dots: int = 5,
    delta: float = 4.0,
    neighbors: Sequence[Rune | ShapeType | str] | None = None,
) -> list[LabeledWindow]:
    """Label every candidate window of a trace (the full answer key for one worksheet)."""
    tau_obs, u_obs = observations(trace)
    return [
        label_window(tau_obs, u_obs, target, a, b, noise=noise, neighbors=neighbors, delta=delta)
        for a, b in candidate_windows(tau_obs, min_dots=min_dots)
    ]


def minimal_type_window(windows: Sequence[LabeledWindow]) -> LabeledWindow | None:
    """Return the narrowest window labeled TYPE (ties: larger margin), or None."""
    hits = [w for w in windows if w.label is WindowLabel.TYPE]
    if not hits:
        return None
    return min(hits, key=lambda w: (w.width, -w.margin))
