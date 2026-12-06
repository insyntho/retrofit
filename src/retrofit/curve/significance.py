"""Is a corner real? A global envelope test of the hot strip against observation noise.

The hot strip (``Ride.hot_segments``) is where |bend| > 1. On noisy dots the rebuilt path
wiggles, and a wiggle can be sharper than a real corner. This module asks, for every
breadcrumb of the ride, whether the bend there is larger than noise alone could make it:

* Null hypothesis: nothing is happening, the curve is the least-squares straight line through
  the dots, observed with the app's own noise estimate (``Curve.noise``, per observation,
  Gaussian, the model ``estimate_noise`` assumes) at the same timestamps and replicate counts.
* Each simulated data set goes through the app's exact path pipeline (midpoint refinement,
  chord-length Greville knots, the Schoenberg B-spline, |bend| at the ride's breadcrumb times)
  in the data's own frame: the data's height scale and Talbot banking, the ruler the cut
  |bend| > 1 is defined on. Re-normalizing and re-banking each simulation instead zooms the
  frame onto the noise (a noisy line banks steep and fills the arena): on a pulse case with
  2.5% noise the nulls' sharpest bend was ~4200 against the real peak's 59. All of it is
  batched (torch, float64): on a GPU every simulation of a curve is evaluated at once, exactly
  (de Boor evaluation at each point, safeguarded Newton for each breadcrumb's parameter).
* Test: the one-sided ('greater') global extreme rank length (ERL) envelope, Myllymaki &
  Mrkvicka, "GET: Global envelopes in R", arXiv:1911.06583, appendix A.1-A.2, eqs. 7-10
  (ERL: Myllymaki et al. 2017, JRSS-B 79:381; Narisetty & Nair 2016, JASA 111:1705). The
  observed curve leaves the 100(1 - alpha)% envelope somewhere iff the test rejects at level
  alpha (the envelope's intrinsic graphical interpretation, their Definition 2.1), and the
  breadcrumbs where it leaves are the reasons for the rejection.

A corner counts at level alpha where it is a corner (|bend| > 1) and its bend is above the
envelope. Between breadcrumbs the excess over the envelope is read linearly in distance.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata

from retrofit.curve.ride import Ride
from retrofit.types import FloatArray, TraceData

_DTYPE = torch.float64
_EPS = float(np.finfo(np.float64).eps)


def default_device() -> torch.device:
    """The GPU when there is one, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- batched path pipeline


def _talbot_batched(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``geometry.talbot_aspect`` for a batch of heights y (B, n) over shared times x (n,).

    Same objective, same convex derivative in b = log a, same bracket from the Manhattan
    solution; the root is found by bisection to brentq's tolerance (xtol 1e-14, rtol 4 eps).
    """
    dx = (x[1:] - x[:-1]).abs()
    dy = (y[:, 1:] - y[:, :-1]).abs()
    sx = float(dx.sum())
    sy = dy.sum(dim=1)
    ok = (sy > 0.0) & (sx > 0.0)
    dx2, dy2 = dx * dx, dy * dy

    def slope(b: torch.Tensor) -> torch.Tensor:
        lo = dx2[None, :] * torch.exp(-b)[:, None]
        hi = dy2 * torch.exp(b)[:, None]
        length = torch.sqrt(lo + hi)
        safe = torch.where(length > 0.0, length, torch.ones_like(length))
        return torch.where(length > 0.0, (hi - lo) / (2.0 * safe), 0.0).sum(dim=1)

    b0 = torch.log(torch.where(ok, sy, torch.ones_like(sy)) / (sx if sx > 0.0 else 1.0))
    lo_b, hi_b = b0 - 1.0, b0 + 1.0
    while True:
        grow = ok & (slope(lo_b) > 0.0)
        if not bool(grow.any()):
            break
        lo_b = torch.where(grow, lo_b - 1.0, lo_b)
    while True:
        grow = ok & (slope(hi_b) < 0.0)
        if not bool(grow.any()):
            break
        hi_b = torch.where(grow, hi_b + 1.0, hi_b)
    for _ in range(200):
        mid = 0.5 * (lo_b + hi_b)
        above = slope(mid) > 0.0
        hi_b = torch.where(above, mid, hi_b)
        lo_b = torch.where(above, lo_b, mid)
        if bool(((hi_b - lo_b) <= 1e-14 + 4.0 * _EPS * mid.abs()).all()):
            break
    return torch.where(ok, torch.exp(0.5 * (lo_b + hi_b)), torch.ones_like(sy))


def _deboor(t: torch.Tensor, c: torch.Tensor, k: int, q: torch.Tensor) -> torch.Tensor:
    """Value of the B-splines (knots t (B, L), coefficients c (B, n), degree k) at q (B, M)."""
    n = c.shape[1]
    if k == 0:
        span = (torch.searchsorted(t, q, right=True) - 1).clamp(0, n - 1)
        return c.gather(1, span)
    span = (torch.searchsorted(t, q, right=True) - 1).clamp(k, n - 1)
    d = [c.gather(1, span - k + j) for j in range(k + 1)]
    for r in range(1, k + 1):
        for j in range(k, r - 1, -1):
            left = t.gather(1, span - k + j)
            right = t.gather(1, span + 1 + j - r)
            alpha = (q - left) / (right - left)
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
    return d[k]


def _derivative(t: torch.Tensor, c: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Knots and coefficients of the derivative spline (as ``scipy`` BSpline.derivative)."""
    n = c.shape[1]
    dt = t[:, k + 1 : n + k] - t[:, 1:n]
    safe = torch.where(dt > 0.0, dt, torch.ones_like(dt))
    dc = torch.where(dt > 0.0, k * (c[:, 1:] - c[:, :-1]) / safe, 0.0)
    return t[:, 1:-1].contiguous(), dc


def _schoenberg_knots(bx: torch.Tensor, by: torch.Tensor, k: int) -> torch.Tensor:
    """Chord-length Greville clamped knots of ``pen.schoenberg_bspline_path``, per row."""
    b, n = bx.shape
    dq = torch.hypot(bx[:, 1:] - bx[:, :-1], by[:, 1:] - by[:, :-1])
    total = dq.sum(dim=1, keepdim=True)
    flat = total[:, 0] <= 1e-12
    safe = torch.where(total > 0.0, total, torch.ones_like(total))
    q = torch.cat([torch.zeros_like(total), torch.cumsum(dq, dim=1) / safe], dim=1)
    q[:, -1] = 1.0
    if bool(flat.any()):
        even = torch.linspace(0.0, 1.0, n, dtype=_DTYPE, device=bx.device)
        q = torch.where(flat[:, None], even[None, :], q)
    n_int = n - k - 1
    if n_int > 0:
        cs = torch.cat([torch.zeros_like(total), torch.cumsum(q, dim=1)], dim=1)
        j = torch.arange(n_int, device=bx.device)
        interior = (cs[:, j + k + 1] - cs[:, j + 1]) / k
    else:
        interior = q[:, :0]
    zeros = torch.zeros((b, k + 1), dtype=_DTYPE, device=bx.device)
    return torch.cat([zeros, interior, zeros + 1.0], dim=1).contiguous()


def batched_bends(
    tau: FloatArray,
    heights: FloatArray | torch.Tensor,
    tau_eval: FloatArray,
    *,
    degree: int,
    refine: int,
    banking: float | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """|bend| (banked frame) of the app's B-spline path at the times ``tau_eval``.

    ``heights`` (B, n) are normalized mean heights at the shared normalized times ``tau`` (n,),
    one data set per row. Returns (B, M), exactly what ``build_curve`` + ``ExactPath`` give
    for each row (Talbot banking, midpoint refinement, Greville knots, Schoenberg spline).
    With ``banking`` every row is banked by that aspect instead of its own.
    """
    dev = device if device is not None else default_device()
    x = torch.as_tensor(np.asarray(tau, dtype=np.float64), dtype=_DTYPE, device=dev)
    y = torch.as_tensor(heights, dtype=_DTYPE, device=dev)
    if y.ndim == 1:
        y = y[None, :]
    if banking is None:
        a = _talbot_batched(x, y)
    else:
        a = torch.full((y.shape[0],), float(banking), dtype=_DTYPE, device=dev)
    kx, ky = torch.rsqrt(a), torch.sqrt(a)

    for _ in range(max(0, int(refine))):
        x_new = torch.empty(2 * x.numel() - 1, dtype=_DTYPE, device=dev)
        x_new[0::2] = x
        x_new[1::2] = 0.5 * (x[:-1] + x[1:])
        y_new = torch.empty((y.shape[0], 2 * y.shape[1] - 1), dtype=_DTYPE, device=dev)
        y_new[:, 0::2] = y
        y_new[:, 1::2] = 0.5 * (y[:, :-1] + y[:, 1:])
        x, y = x_new, y_new

    n = x.numel()
    k = max(1, min(int(degree), n - 1))
    rows = y.shape[0]
    cx = x[None, :].expand(rows, n).contiguous()
    knots = _schoenberg_knots(cx * kx[:, None], y * ky[:, None], k)

    # Parameter q of every breadcrumb time on every row: tau(q) is strictly increasing
    # (Schoenberg keeps the times' order), so safeguarded Newton inside [0, 1] converges.
    t1, c1 = _derivative(knots, cx, k)
    target = torch.as_tensor(np.asarray(tau_eval, dtype=np.float64), dtype=_DTYPE, device=dev)
    target = target[None, :].expand(rows, -1).contiguous()
    # Start: the control polygon (Greville abscissa xi_i, control time c_i) read linearly,
    # Schoenberg's variation-diminishing approximation of tau(q).
    greville = torch.stack(
        [knots[:, i + 1 : i + k + 1].mean(dim=1) for i in range(n)], dim=1
    ).contiguous()
    j = (torch.searchsorted(cx, target, right=True) - 1).clamp(0, n - 2)
    c0, c1_ = cx.gather(1, j), cx.gather(1, j + 1)
    g0, g1 = greville.gather(1, j), greville.gather(1, j + 1)
    q = (g0 + (target - c0) / (c1_ - c0) * (g1 - g0)).clamp(0.0, 1.0)
    lo, hi = torch.zeros_like(q), torch.ones_like(q)
    last = torch.full_like(q, torch.inf)
    # Safeguarded Newton (rtsafe: Newton inside the bracket, bisection when Newton leaves it
    # or does not halve the residual). A point is done at an exact zero, when Newton's own
    # correction is below rounding (|dq| <= 4 eps on q in [0, 1]), or when floating point
    # cannot split its bracket any further.
    tol = 4.0 * _EPS
    for _ in range(400):
        f = _deboor(knots, cx, k, q) - target
        lo = torch.where(f < 0.0, q, lo)
        hi = torch.where(f > 0.0, q, hi)
        mid = 0.5 * (lo + hi)
        newton = q - f / _deboor(t1, c1, k - 1, q)
        done = (f == 0.0) | (mid <= lo) | (mid >= hi) | ((newton - q).abs() <= tol)
        if bool(done.all()):
            break
        bad = ~torch.isfinite(newton) | (newton <= lo) | (newton >= hi) | (f.abs() > 0.5 * last)
        last = f.abs()
        q = torch.where(done, q, torch.where(bad, mid, newton))

    t2, c2 = _derivative(t1, c1, k - 1)
    u1_t, u1_c = _derivative(knots, y, k)
    u2_t, u2_c = _derivative(u1_t, u1_c, k - 1)
    x1 = kx[:, None] * _deboor(t1, c1, k - 1, q)
    x2 = kx[:, None] * _deboor(t2, c2, k - 2, q) if k >= 2 else torch.zeros_like(q)
    y1 = ky[:, None] * _deboor(u1_t, u1_c, k - 1, q)
    y2 = ky[:, None] * _deboor(u2_t, u2_c, k - 2, q) if k >= 2 else torch.zeros_like(q)
    speed = torch.hypot(x1, y1)
    return ((x1 * y2 - y1 * x2) / (speed * speed * speed)).abs()


# ---------------------------------------------------------------- null model


def null_heights(
    trace: TraceData,
    sigma: float,
    n_sim: int,
    *,
    seed: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Mean heights (n_sim, n) of data simulated from the straight-line null, data frame.

    The line is the least-squares fit to every observation (replicates included) in the
    data's normalized frame. Each simulated observation is the line plus Gaussian noise of sd
    ``sigma`` at the observed timestamps with the observed replicate pattern, kept in the
    data's frame (no re-normalization).
    """
    dev = device if device is not None else default_device()
    u_obs = np.atleast_2d(np.asarray(trace.y_raw, dtype=np.float64).T).T / trace.scale.y_scale
    finite = np.isfinite(u_obs)
    tau_rep = np.broadcast_to(np.asarray(trace.tau, dtype=np.float64)[:, None], u_obs.shape)
    slope, intercept = np.polyfit(tau_rep[finite], u_obs[finite], 1)
    line = intercept + slope * np.asarray(trace.tau, dtype=np.float64)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    mask = torch.as_tensor(finite, device=dev)
    noise = torch.randn((n_sim, *u_obs.shape), generator=gen, dtype=_DTYPE, device=dev)
    sim = torch.as_tensor(line, dtype=_DTYPE, device=dev)[None, :, None] + sigma * noise
    counts = mask.sum(dim=1).to(_DTYPE)
    return torch.where(mask[None], sim, 0.0).sum(dim=2) / counts[None, :]


# ---------------------------------------------------------------- ERL envelope


@dataclass(frozen=True, slots=True)
class Envelope:
    """One-sided ('greater') global ERL envelope; row 0 of the functions is the data."""

    measure: FloatArray  # ERL measure E_i of every function (small = extreme)
    p_value: float
    upper: dict[float, FloatArray]  # alpha -> upper envelope over the d points


def erl_envelope(functions: FloatArray, alphas: tuple[float, ...]) -> Envelope:
    """Global ERL envelope of GET appendix A.2 (eqs. 7, 9, 10), alternative 'greater'.

    ``functions`` is (s, d): the observed function first, then s - 1 simulations. Pointwise
    raw ranks with mid-ranks for ties; R_ik = s + 1 - r_ik; each R_i sorted ascending; E_i is
    the share of vectors before it in the lexical order of the sorted rank vectors;
    p = sum_i 1(E_i <= E_1) / s; E_(alpha) is the largest E_i with #{E_j < E_(alpha)} <= alpha s,
    and the upper envelope is the pointwise max over the functions with E_i >= E_(alpha).
    """
    t = np.asarray(functions, dtype=np.float64)
    s = t.shape[0]
    ranks = s + 1.0 - rankdata(t, method="average", axis=0)
    ordered = np.sort(ranks, axis=1)
    order = np.lexsort(ordered.T[::-1])
    sorted_rows = ordered[order]
    new_group = np.ones(s, dtype=bool)
    new_group[1:] = np.any(sorted_rows[1:] != sorted_rows[:-1], axis=1)
    group_start = np.maximum.accumulate(np.where(new_group, np.arange(s), 0))
    before = np.empty(s, dtype=np.float64)
    before[order] = group_start
    measure = before / s
    p_value = float(np.sum(measure <= measure[0])) / s

    levels = np.unique(measure)
    n_below = np.searchsorted(np.sort(measure), levels, side="left")
    upper: dict[float, FloatArray] = {}
    for alpha in alphas:
        allowed = levels[n_below <= alpha * s]
        cut = float(allowed.max())
        upper[float(alpha)] = t[measure >= cut].max(axis=0)
    return Envelope(measure=measure, p_value=p_value, upper=upper)


# ---------------------------------------------------------------- corner test


@dataclass(frozen=True, slots=True)
class CornerTest:
    """Corners of one ride that beat the noise envelope, per significance level alpha."""

    alphas: tuple[float, ...]
    n_sim: int
    sigma: float
    p_value: float
    bend: FloatArray  # |bend| of the data at the breadcrumbs (same pipeline as the nulls)
    upper: dict[float, FloatArray]
    segments: dict[float, tuple[tuple[float, float], ...]]  # distance intervals
    windows: dict[float, tuple[tuple[float, float], ...]]  # normalized time intervals


def _positive_runs(s: FloatArray, v: FloatArray) -> list[tuple[float, float]]:
    """Intervals of s where the piecewise-linear v is above zero."""
    out: list[tuple[float, float]] = []
    start = float(s[0]) if v[0] > 0.0 else None
    for i in range(v.size - 1):
        a, b = float(v[i]), float(v[i + 1])
        if (a > 0.0) != (b > 0.0):
            cross = float(s[i] + (a / (a - b)) * (s[i + 1] - s[i]))
            if b > 0.0:
                start = cross
            elif start is not None:
                out.append((start, cross))
                start = None
    if start is not None:
        out.append((start, float(s[-1])))
    return [(a, b) for a, b in out if b > a]


def _intersect(
    a: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    out = []
    for a0, a1 in a:
        for b0, b1 in b:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                out.append((lo, hi))
    return tuple(sorted(out))


def corner_test(
    trace: TraceData,
    ride: Ride,
    sigma: float,
    *,
    degree: int,
    refine: int,
    alphas: tuple[float, ...],
    n_sim: int,
    seed: int = 0,
    device: torch.device | None = None,
) -> CornerTest:
    """Which of the ride's corners beat the straight-line noise envelope, per alpha."""
    dev = device if device is not None else default_device()
    data = torch.as_tensor(np.asarray(trace.u_mean, dtype=np.float64), dtype=_DTYPE, device=dev)
    sims = null_heights(trace, sigma, n_sim, seed=seed, device=dev)
    tau = torch.as_tensor(np.asarray(trace.tau, dtype=np.float64), dtype=_DTYPE, device=dev)
    banking = float(_talbot_batched(tau, data[None, :])[0])
    bends = batched_bends(
        trace.tau,
        torch.cat([data[None, :], sims], dim=0),
        ride.time,
        degree=degree,
        refine=refine,
        banking=banking,
        device=dev,
    )
    functions = bends.cpu().numpy()
    env = erl_envelope(functions, alphas)
    observed = functions[0]
    segments: dict[float, tuple[tuple[float, float], ...]] = {}
    windows: dict[float, tuple[tuple[float, float], ...]] = {}
    for alpha in env.upper:
        beyond = _positive_runs(ride.distance, observed - env.upper[alpha])
        segs = _intersect(ride.hot_segments(), beyond)
        segments[alpha] = segs
        windows[alpha] = tuple(
            (
                float(np.interp(a, ride.distance, ride.time)),
                float(np.interp(b, ride.distance, ride.time)),
            )
            for a, b in segs
        )
    return CornerTest(
        alphas=tuple(float(a) for a in alphas),
        n_sim=int(n_sim),
        sigma=float(sigma),
        p_value=env.p_value,
        bend=observed,
        upper=env.upper,
        segments=segments,
        windows=windows,
    )


def corner_test_curve(curve, **kwargs) -> CornerTest:  # type: ignore[no-untyped-def]
    """``corner_test`` for a built Curve (B-spline pen with a ride), with its own noise."""
    if curve.ride is None:
        raise ValueError("the curve has no ride (B-spline pen of degree >= 3 needed)")
    return corner_test(
        curve.trace,
        curve.ride,
        curve.noise,
        degree=curve.config.bspline_degree,
        refine=curve.config.bspline_refine,
        **kwargs,
    )


__all__ = [
    "CornerTest",
    "Envelope",
    "batched_bends",
    "corner_test",
    "corner_test_curve",
    "default_device",
    "erl_envelope",
    "null_heights",
]
