"""Where the evidence for a rune lives: deviation from the best-fitting rival (T-optimality).

Atkinson & Fedorov (1975) measure how well a design (a set of sampling times) separates a
true model from a rival by the squared deviation between the true curve and the rival's
best fit to it. Here the design is fixed: it is the sample's own dots. For a window W and a
rival R:

    D_R(W) = sum over dots x_i in W of (f_true(x_i) - f_R*(x_i))^2 / sigma^2,

where f_R* is R fitted to the *noise-free* true curve inside W. D_R is the expected extra
residual (in noise units) that the rival pays on this window. Plugging expected residuals
into AICc gives an expected margin that does not depend on one noise draw:

    RSS_T ~ (n - k_T) sigma^2,   RSS_R ~ (n - k_R) sigma^2 + D_R sigma^2.

The deviation curve d_R(x) = f_true(x) - f_R*(x) shows *where* along the curve the evidence
against rival R sits. A window must cover enough of it, for every rival, to be a TYPE box.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lib.types import FloatArray
from src.gen.labeler.families import FAMILIES
from src.gen.labeler.label import (
    WindowLabel,
    candidate_windows,
    fit_rune,
    verdict_from_margins,
)
from src.gen.recipes import CONFUSABLE_NEIGHBORS
from src.gen.types import RUNE_TO_ALIAS, RuneSpec, ShapeType, resolve_rune


@dataclass(frozen=True, slots=True)
class ExpectedWindow:
    """Noise-free expected verdict for one window."""

    tau_start: float
    tau_end: float
    n_obs: int
    target_rune: RuneSpec
    margins: dict[RuneSpec, float]

    @property
    def target(self) -> ShapeType:
        """Legacy ShapeType alias for target_rune."""
        return RUNE_TO_ALIAS[self.target_rune]

    def label(self, delta: float = 4.0) -> WindowLabel:
        return verdict_from_margins(self.target_rune, self.margins, delta)

    @property
    def width(self) -> float:
        return self.tau_end - self.tau_start

    @property
    def margin(self) -> float:
        return min(self.margins.values()) if self.margins else float("inf")


def _min_params(rune: RuneSpec) -> int:
    return min(form.n_params for form in FAMILIES[rune])


def _expected_aicc(rss_sigma2: float, n: int, k_model: int) -> float:
    k = k_model + 1
    if n - k - 1 <= 0:
        return float("inf")
    mse = max(rss_sigma2 / n, 1e-12)
    return float(n * np.log(mse) + 2.0 * k + (2.0 * k * (k + 1.0)) / (n - k - 1))


def rival_deviation(
    tau_dense: FloatArray,
    u_true: FloatArray,
    rival: RuneSpec | ShapeType | str,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> FloatArray:
    """Return f_true - f_rival* on tau_dense, with the rival fit to the true curve in window."""
    rival_rune = resolve_rune(rival)
    span = max(tau_end - tau_start, 1e-9)
    mask = (tau_dense >= tau_start - 1e-12) & (tau_dense <= tau_end + 1e-12)
    x = (tau_dense[mask] - tau_start) / span
    fit = fit_rune(rival_rune, x, u_true[mask], var_floor=1e-12)
    form = next(f for f in FAMILIES[rival_rune] if f.name == fit.form)
    out = np.full_like(tau_dense, np.nan)
    out[mask] = u_true[mask] - form.evaluate(x, fit.params)
    return out


def expected_window(
    tau_dense: FloatArray,
    u_true: FloatArray,
    tau_dots: FloatArray,
    target: RuneSpec | ShapeType | str,
    tau_start: float,
    tau_end: float,
    *,
    noise: float,
    neighbors: Sequence[RuneSpec | ShapeType | str] | None = None,
    warm: dict[RuneSpec, dict[str, FloatArray]] | None = None,
) -> ExpectedWindow:
    """Expected AICc margin of target over each rival on this window's dots (noise-free).

    As in the T-criterion, each rival is fit to the noise-free true values *at the design
    points* (the dots inside the window) and D_R is its residual sum of squares / sigma^2.
    Fits use global tau, valid for crops of autonomous solutions (E-001 C1), so parameters
    from a neighboring window are a good warm start. ``warm`` is updated in place.
    """
    target_rune = resolve_rune(target)
    rivals = (
        tuple(resolve_rune(r) for r in neighbors)
        if neighbors is not None
        else CONFUSABLE_NEIGHBORS[target_rune]
    )
    in_win = (tau_dots >= tau_start - 1e-12) & (tau_dots <= tau_end + 1e-12)
    x = tau_dots[in_win]
    y = np.interp(x, tau_dense, u_true)
    n = int(x.size)
    sigma2 = max(noise * noise, 1e-10)
    k_t = _min_params(target_rune)
    d_t = 0.0
    if n - (k_t + 1) - 1 > 0:
        t_fit = fit_rune(
            target_rune, x, y, var_floor=1e-14, warm=None if warm is None else warm.get(target_rune)
        )
        if warm is not None:
            warm.setdefault(target_rune, {})[t_fit.form] = t_fit.params
        d_t = float(t_fit.rss / sigma2)
        k_t = t_fit.n_params
    aicc_t = _expected_aicc(max(n - k_t, 1) + d_t, n, k_t)
    margins: dict[RuneSpec, float] = {}
    for rival in rivals:
        k_r = _min_params(rival)
        if n - (k_r + 1) - 1 <= 0 or not np.isfinite(aicc_t):
            # A model that cannot be evaluated on these dots cannot be ruled out either
            # (same strict rule as label_window: rival-not-evaluable -> not a TYPE box).
            margins[rival] = float("-inf")
            continue
        fit = fit_rune(rival, x, y, var_floor=1e-14, warm=None if warm is None else warm.get(rival))
        if warm is not None:
            warm.setdefault(rival, {})[fit.form] = fit.params
        d_sum = float(fit.rss / sigma2)
        aicc_r = _expected_aicc(max(n - fit.n_params, 1) + d_sum, n, fit.n_params)
        margins[rival] = aicc_r - aicc_t
    return ExpectedWindow(tau_start, tau_end, n, target_rune, margins)


def evidence_box(
    tau_dense: FloatArray,
    u_true: FloatArray,
    tau_dots: FloatArray,
    target: RuneSpec | ShapeType | str,
    *,
    noise: float,
    delta: float = 4.0,
    min_dots: int = 5,
    neighbors: Sequence[RuneSpec | ShapeType | str] | None = None,
) -> tuple[ExpectedWindow | None, list[ExpectedWindow]]:
    """Smallest window whose expected margin beats every rival by delta; plus all windows."""
    wins = [
        expected_window(tau_dense, u_true, tau_dots, target, a, b, noise=noise, neighbors=neighbors)
        for a, b in candidate_windows(tau_dots, min_dots=min_dots)
    ]
    hits = [w for w in wins if w.label(delta) is WindowLabel.TYPE]
    best = min(hits, key=lambda w: (w.width, -w.margin)) if hits else None
    return best, wins


def window_edges(dots: FloatArray, i: int, j: int) -> tuple[float, float]:
    """Window [start, end] covering unique dots i..j, with edges midway to the neighbors."""
    lo = float(dots[0]) if i == 0 else 0.5 * float(dots[i - 1] + dots[i])
    hi = float(dots[-1]) if j == dots.size - 1 else 0.5 * float(dots[j] + dots[j + 1])
    return lo, hi


def minimal_evidence_window(
    tau_dense: FloatArray,
    u_true: FloatArray,
    dots: FloatArray,
    target: RuneSpec | ShapeType | str,
    *,
    noise: float,
    delta: float = 4.0,
    min_dots: int = 5,
    neighbors: Sequence[RuneSpec | ShapeType | str] | None = None,
) -> tuple[ExpectedWindow | None, tuple[int, int] | None]:
    """Pruned search for the narrowest window with expected margin >= delta.

    Same answer as ``evidence_box`` up to ties, but for each start it stops at the first end
    that succeeds and skips ends that cannot beat the narrowest window found so far.
    """
    best: ExpectedWindow | None = None
    best_ij: tuple[int, int] | None = None
    warm: dict[RuneSpec, dict[str, FloatArray]] = {}
    for i in range(dots.size - min_dots + 1):
        for j in range(i + min_dots - 1, dots.size):
            lo, hi = window_edges(dots, i, j)
            if best is not None and hi - lo >= best.width:
                break
            w = expected_window(
                tau_dense,
                u_true,
                dots,
                target,
                lo,
                hi,
                noise=noise,
                neighbors=neighbors,
                warm=warm,
            )
            if w.label(delta) is WindowLabel.TYPE:
                if best is None or (w.width, -w.margin) < (best.width, -best.margin):
                    best, best_ij = w, (i, j)
                break
    return best, best_ij
