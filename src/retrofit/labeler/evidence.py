"""Where the evidence for a Type lives: deviation from the best-fitting rival (T-optimality).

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

from retrofit.generator.recipes import CONFUSABLE_NEIGHBORS
from retrofit.generator.types import ShapeType
from retrofit.labeler.families import FAMILIES
from retrofit.labeler.label import candidate_windows, fit_type
from retrofit.types import FloatArray


@dataclass(frozen=True, slots=True)
class ExpectedWindow:
    """Noise-free expected verdict for one window."""

    tau_start: float
    tau_end: float
    n_obs: int
    margins: dict[ShapeType, float]

    @property
    def width(self) -> float:
        return self.tau_end - self.tau_start

    @property
    def margin(self) -> float:
        return min(self.margins.values()) if self.margins else float("inf")


def _min_params(shape_type: ShapeType) -> int:
    return min(form.n_params for form in FAMILIES[shape_type])


def _expected_aicc(rss_sigma2: float, n: int, k_model: int) -> float:
    k = k_model + 1
    if n - k - 1 <= 0:
        return float("inf")
    mse = max(rss_sigma2 / n, 1e-12)
    return float(n * np.log(mse) + 2.0 * k + (2.0 * k * (k + 1.0)) / (n - k - 1))


def rival_deviation(
    tau_dense: FloatArray,
    u_true: FloatArray,
    rival: ShapeType,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> FloatArray:
    """Return f_true - f_rival* on tau_dense, with the rival fit to the true curve in window."""
    span = max(tau_end - tau_start, 1e-9)
    mask = (tau_dense >= tau_start - 1e-12) & (tau_dense <= tau_end + 1e-12)
    x = (tau_dense[mask] - tau_start) / span
    fit = fit_type(rival, x, u_true[mask], var_floor=1e-12)
    form = next(f for f in FAMILIES[rival] if f.name == fit.form)
    out = np.full_like(tau_dense, np.nan)
    out[mask] = u_true[mask] - form.evaluate(x, fit.params)
    return out


def expected_window(
    tau_dense: FloatArray,
    u_true: FloatArray,
    tau_dots: FloatArray,
    target: ShapeType,
    tau_start: float,
    tau_end: float,
    *,
    noise: float,
    neighbors: Sequence[ShapeType] | None = None,
) -> ExpectedWindow:
    """Expected AICc margin of target over each rival on this window's dots (noise-free)."""
    rivals = tuple(neighbors) if neighbors is not None else CONFUSABLE_NEIGHBORS[target]
    in_win = (tau_dots >= tau_start - 1e-12) & (tau_dots <= tau_end + 1e-12)
    n = int(np.sum(in_win))
    sigma2 = max(noise * noise, 1e-10)
    k_t = _min_params(target)
    aicc_t = _expected_aicc(max(n - k_t, 1), n, k_t)
    margins: dict[ShapeType, float] = {}
    for rival in rivals:
        dev = rival_deviation(tau_dense, u_true, rival, tau_start, tau_end)
        d_at_dots = np.interp(tau_dots[in_win], tau_dense, np.nan_to_num(dev))
        d_sum = float(np.sum(d_at_dots * d_at_dots) / sigma2)
        k_r = _min_params(rival)
        aicc_r = _expected_aicc(max(n - k_r, 1) + d_sum, n, k_r)
        # A model that cannot be evaluated on these dots cannot be ruled out either
        # (same strict rule as label_window: rival-not-evaluable -> not a TYPE box).
        ok = np.isfinite(aicc_r) and np.isfinite(aicc_t)
        margins[rival] = aicc_r - aicc_t if ok else float("-inf")
    return ExpectedWindow(tau_start, tau_end, n, margins)


def evidence_box(
    tau_dense: FloatArray,
    u_true: FloatArray,
    tau_dots: FloatArray,
    target: ShapeType,
    *,
    noise: float,
    delta: float = 4.0,
    min_dots: int = 5,
    neighbors: Sequence[ShapeType] | None = None,
) -> tuple[ExpectedWindow | None, list[ExpectedWindow]]:
    """Smallest window whose expected margin beats every rival by delta; plus all windows."""
    wins = [
        expected_window(tau_dense, u_true, tau_dots, target, a, b, noise=noise, neighbors=neighbors)
        for a, b in candidate_windows(tau_dots, min_dots=min_dots)
    ]
    hits = [w for w in wins if np.isfinite(w.margin) and w.margin >= delta]
    best = min(hits, key=lambda w: (w.width, -w.margin)) if hits else None
    return best, wins
