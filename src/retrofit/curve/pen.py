"""String construction: noise estimation, linear smoothing, and adaptive cubic B-spline fitting.

Pipeline for turning sparse, noisy observations ``(tau, u)`` into one smooth C^2 cubic B-spline:
1. ``estimate_noise``: uneven-grid local polynomial pseudo-residuals (Gasser, Sroka &
   Jennen-Steinmetz, Biometrika 1986), or exact replicate SD when replicates are present.
2. ``whittaker_smoother``: noise-aware cubic-roughness linear smoother (Whittaker 1923; Reinsch
   1967; Wahba 1978, JRSS-B 40:364) with unit-arch prior ``2 / pi^4``. Reproduces every straight
   line identically (``S @ (a + b * tau) == a + b * tau``) and serves both as the knot-ordering
   guide and as the exchangeable linear operator ``S`` inside the GPU noise test.
3. ``fit_adaptive_bspline``: parameter-free greedy vertical Ramer-Douglas-Peucker (RDP) knot
   ordering + weighted least-squares (WLS) cubic B-spline fit to *all* raw observations, choosing
   the control-point count ``m`` by exact Schwarz BIC (``RSS_w / sigma^2 + m * ln(n)``, Schwarz
   1978; GeDS knot-placement spirit, Kaishev et al. 2015). Redundant/close noisy dots collapse
   into clean spans while every measurement still contributes to the fitted control points.
4. ``schoenberg_bspline_path``: direct clamped cubic B-spline on chord-length Greville knots
   (Schoenberg 1946), used directly for noiseless stage-1 ``truth`` curves (``denoise=False``).
"""

import math
from typing import Any

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear

from retrofit.types import FloatArray

# Reciprocal of the standard normal quartile Phi^-1(3/4), so MAD of |N(0, sigma^2)| equals sigma.
_NORM_MAD_SCALE = 1.482602218505602
# Popoviciu's inequality: any distribution supported on [0, 1] has standard deviation <= 1/2.
_POPOVICIU_MAX_STD = 0.5
# Wahba (1978) roughness prior scale on [0, 1] x [0, 1]: a unit-amplitude arch sin(pi * tau) has
# integral_0^1 (u'')^2 dtau = pi^4 / 2, giving unit signal-to-prior precision 2 / pi^4.
_WAHBA_PRIOR = 2.0 / (math.pi**4)
# Maximum squared Lagrange weight sum ||w||^2 before uneven spacing makes quadratic interpolation
# noisier than 2-point linear interpolation (strictly a function of timestamps tau, never heights).
_MAX_QUAD_LEVERAGE = 6.0


def _chord_greville_knots(x_ctrl: FloatArray, y_ctrl: FloatArray, degree: int) -> FloatArray:
    """Clamped Greville knot vector parameterized by chord length along ``(x_ctrl, y_ctrl)``."""
    n_ctrl = x_ctrl.size
    k = max(1, min(int(degree), n_ctrl - 1))
    dq = np.hypot(np.diff(x_ctrl), np.diff(y_ctrl))
    q_sum = float(np.sum(dq))
    if q_sum <= 1e-12:
        q = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float64)
    else:
        q = np.concatenate([[0.0], np.cumsum(dq) / q_sum])
        q[-1] = 1.0

    n_int = n_ctrl - k - 1
    if n_int > 0:
        interior = np.array(
            [float(np.mean(q[j + 1 : j + k + 1])) for j in range(n_int)],
            dtype=np.float64,
        )
    else:
        interior = np.array([], dtype=np.float64)
    return np.concatenate([np.zeros(k + 1), interior, np.ones(k + 1)])


def schoenberg_bspline_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    degree: int = 3,
    n_fine: int = 512,
    return_splines: bool = False,
) -> Any:
    """Construct a clamped Schoenberg variation-diminishing B-spline path in ``(tau, u)``.

    With ``return_splines=True``, returns the exact parametric ``(BSpline, BSpline)`` pair so
    downstream geometry and the physical Tracer ride the exact polynomial pieces without a grid.
    By Schoenberg's theorem (1946), chord-length Greville clamped knots keep the curve inside the
    convex hull of its control polygon and preserve strict time monotonicity.
    """
    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    if tx.ndim != 1 or uy.ndim != 1 or tx.size != uy.size:
        raise ValueError("tau_obs and u_obs must be 1D arrays of equal length")
    if tx.size < 2:
        raise ValueError("At least 2 observations are required")
    if not np.all(np.diff(tx) > 0.0):
        raise ValueError("tau_obs must be strictly increasing")
    if n_fine < 16:
        raise ValueError(f"n_fine must be >= 16, got {n_fine}")

    k = max(1, min(int(degree), tx.size - 1))
    knots = _chord_greville_knots(tx, uy, k)
    spl_t = BSpline(knots, tx, k)
    spl_u = BSpline(knots, uy, k)
    if return_splines:
        return spl_t, spl_u

    qf = np.linspace(0.0, 1.0, n_fine, dtype=np.float64)
    tau_fine = np.asarray(spl_t(qf), dtype=np.float64)
    tau_fine[0] = float(tx[0])
    tau_fine[-1] = float(tx[-1])
    u_fine = np.maximum(np.asarray(spl_u(qf), dtype=np.float64), 0.0)
    if not np.all(np.diff(tau_fine) > 0.0):
        raise ValueError("Schoenberg B-spline produced non-monotonic tau_fine")
    return tau_fine, u_fine


def estimate_noise(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    replicate_var: float | None = None,
) -> float:
    """Estimate normalized noise ``sigma`` robustly on uneven grids without selection bias.

    Uses exact replicate SD when replicate measurements are present; otherwise uses leave-one-out
    normalized local polynomial pseudo-residuals (Gasser, Sroka & Jennen-Steinmetz, Biometrika
    1986, 73:625-633). Choosing 3-point quadratic vs 2-point linear weights strictly from the
    timestamp leverage ``||w||^2`` (never from ``u_obs``) keeps every pseudo-residual distributed
    as ``|N(0, sigma^2)|`` on Gaussian noise while reducing smooth-curve bias to ``O(h^3)``.
    """
    if replicate_var is not None and np.isfinite(replicate_var) and replicate_var > 0.0:
        return float(np.clip(math.sqrt(replicate_var), 0.0, _POPOVICIU_MAX_STD))

    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    n = tx.size
    if n < 4:
        return 0.0

    res_norm: list[float] = []
    for i in range(1, n - 1):
        cand = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        used_quad = False
        if len(cand) >= 3:
            # Quantize distances to 1e-12 so ULP jitter under unit scaling never flips ties.
            cand.sort(key=lambda j: (round(abs(float(tx[j] - tx[i])), 12), j))
            nb = sorted(cand[:3])
            dx = tx[nb] - tx[i]
            d01 = float(dx[0] - dx[1])
            d02 = float(dx[0] - dx[2])
            d12 = float(dx[1] - dx[2])
            if abs(d01 * d02 * d12) > 1e-18:
                w = np.array(
                    [
                        (dx[1] * dx[2]) / (d01 * d02),
                        (dx[0] * dx[2]) / (-d01 * d12),
                        (dx[0] * dx[1]) / (d02 * d12),
                    ],
                    dtype=np.float64,
                )
                w2 = float(np.dot(w, w))
                if w2 <= _MAX_QUAD_LEVERAGE:
                    u_quad = float(np.dot(w, uy[nb]))
                    res_norm.append(abs(float(uy[i]) - u_quad) / math.sqrt(1.0 + w2))
                    used_quad = True
        if not used_quad:
            span_lr = max(float(tx[i + 1] - tx[i - 1]), 1e-12)
            a = float(tx[i] - tx[i - 1]) / span_lr
            u_lin = (1.0 - a) * float(uy[i - 1]) + a * float(uy[i + 1])
            denom_lin = math.sqrt(1.0 + (1.0 - a) ** 2 + a**2)
            res_norm.append(abs(float(uy[i]) - u_lin) / denom_lin)

    sigma = _NORM_MAD_SCALE * float(np.median(np.asarray(res_norm, dtype=np.float64)))
    return float(np.clip(sigma, 0.0, _POPOVICIU_MAX_STD))


def whittaker_smoother(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    sigma: float,
    *,
    counts: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Noise-aware cubic-roughness linear smoother ``(u_smooth, S_matrix)`` on uneven timestamps.

    Minimizes ``sum_i ((u_hat_i - u_i) / sigma_i)^2 + (2 / pi^4) * integral (u_hat'')^2 dtau``
    (Whittaker 1923; Reinsch 1967; Wahba 1978, JRSS-B 40:364), where ``sigma_i = sigma / sqrt(m_i)``
    for replicate count ``m_i``. Because the second-difference operator annihilates every affine
    function, any straight line is reproduced identically (``S @ (a + b * tau) == a + b * tau``),
    and ``S`` depends only on ``(tau_obs, sigma, counts)`` — never on ``u_obs`` — preserving exact
    exchangeability when applied to both data and straight-line null simulations.
    """
    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    n = tx.size
    if n < 4 or sigma <= 1e-9:
        return uy.copy(), np.eye(n, dtype=np.float64)

    m = (
        np.ones(n, dtype=np.float64)
        if counts is None
        else np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    )
    sigma_pt = sigma / np.sqrt(m)
    if float(np.max(sigma_pt)) <= 1e-9:
        return uy.copy(), np.eye(n, dtype=np.float64)

    hl = tx[1:-1] - tx[:-2]
    hr = tx[2:] - tx[1:-1]
    span = hl + hr
    wt = np.sqrt(0.5 * span)
    c = 2.0 / np.maximum(span, 1e-12)
    d_mat = np.zeros((n - 2, n), dtype=np.float64)
    idx = np.arange(n - 2)
    d_mat[idx, idx] = wt * c / np.maximum(hl, 1e-12)
    d_mat[idx, idx + 1] = -wt * c * (1.0 / np.maximum(hl, 1e-12) + 1.0 / np.maximum(hr, 1e-12))
    d_mat[idx, idx + 2] = wt * c / np.maximum(hr, 1e-12)

    w2 = 1.0 / np.maximum(sigma_pt * sigma_pt, 1e-24)
    lhs = np.diag(w2) + _WAHBA_PRIOR * (d_mat.T @ d_mat)
    s_mat = np.linalg.solve(lhs, np.diag(w2))
    u_smooth = np.maximum(s_mat @ uy, 0.0)
    return u_smooth, s_mat


def _greedy_rdp_subsets(tau: FloatArray, y_guide: FloatArray) -> list[np.ndarray]:
    """Parameter-free greedy vertical Ramer-Douglas-Peucker vertex order ``V_2 ... V_n``.

    Starts with the two endpoints ``{0, n - 1}`` and repeatedly inserts whichever interior point
    has the largest vertical deviation from the current piecewise-linear chord.
    """
    n = tau.size
    kept = [0, n - 1]
    in_kept = np.zeros(n, dtype=bool)
    in_kept[0] = True
    in_kept[-1] = True
    subsets = [np.array(kept, dtype=np.int64)]
    while len(kept) < n:
        ks = sorted(kept)
        err = np.abs(y_guide - np.interp(tau, tau[ks], y_guide[ks]))
        err[in_kept] = -1.0
        j = int(np.argmax(err))
        if err[j] <= 0.0:
            break
        kept.append(j)
        in_kept[j] = True
        subsets.append(np.array(sorted(kept), dtype=np.int64))
    return subsets


def fit_adaptive_bspline(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    sigma: float,
    *,
    kx: float,
    ky: float,
    counts: FloatArray | None = None,
    y_guide: FloatArray | None = None,
) -> tuple[BSpline, BSpline, FloatArray, FloatArray]:
    """Fit a parsimonious C^2 cubic B-spline in the banked frame with zero free constants.

    Step 1: Order interior timestamps by greedy vertical Ramer-Douglas-Peucker on ``y_guide``
            (the Whittaker-smoothed heights) so real geometric knees enter before noise ripples.
    Step 2: For each nested vertex set ``V_m`` (``m = 2 .. n``), build chord-length Greville knots
            in the banked frame ``(kx * tau, ky * y_guide)`` and fit the vertical B-spline control
            points to *all* raw observations via weighted least squares (full column rank by
            Schoenberg-Whitney since every control timestamp is an observed timestamp).
    Step 3: Pick ``m*`` minimizing exact Schwarz BIC (``RSS_w / sigma^2 + m * ln(n)``, Schwarz
            1978, Ann. Statist. 6:461). When ``sigma == 0`` (exact noiseless data), pick the
            smallest ``m`` whose weighted residual vanishes to machine tolerance.
    Step 4: If ``m* == 2`` (straight line) or ``m* == 3`` (quadratic Bezier), degree-elevate
            identically to a single cubic piece (4 control points) so ``ExactPath`` always rides
            a C^2 cubic spline with zero approximation error.

    Returns ``(spl_x, spl_y, tau_ctrl, u_ctrl)`` where ``spl_x, spl_y`` live in the banked frame
    and ``tau_ctrl, u_ctrl`` are their control points back in normalized ``(tau, u)``.
    """
    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    n = tx.size
    if n < 2:
        raise ValueError("At least 2 observations are required")

    cnt = (
        np.ones(n, dtype=np.float64)
        if counts is None
        else np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    )
    guide = (
        whittaker_smoother(tx, uy, sigma, counts=cnt)[0]
        if y_guide is None
        else np.asarray(y_guide, dtype=np.float64)
    )
    subsets = _greedy_rdp_subsets(tx, guide)
    sw = np.sqrt(cnt)
    qf_inv = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    eps_zero = math.sqrt(float(np.finfo(np.float64).eps)) * n
    log_n = math.log(max(n, 2))
    u_lo = float(np.min(uy))
    u_hi = float(np.max(uy))

    best_key = (math.inf, math.inf)
    best: tuple[FloatArray, FloatArray, FloatArray, int] | None = None

    for keep in subsets:
        m = int(keep.size)
        k = max(1, min(3, m - 1))
        tau_c = tx[keep]
        ug_c = guide[keep]
        knots = _chord_greville_knots(tau_c * kx, ug_c * ky, k)
        spl_t = BSpline(knots, tau_c, k)
        q_obs = np.interp(tx, np.asarray(spl_t(qf_inv), dtype=np.float64), qf_inv)
        basis = BSpline.design_matrix(q_obs, knots, k).toarray()
        if u_hi > u_lo:
            # Convex bounded WLS: control points stay in [min(u), max(u)], so by the B-spline
            # convex-hull property the curve can never Gibbs-ring above max(u) or below min(u).
            c_u = np.asarray(
                lsq_linear(basis * sw[:, None], uy * sw, bounds=(u_lo, u_hi)).x,
                dtype=np.float64,
            )
        else:
            c_u = np.full(m, u_lo, dtype=np.float64)
        rss_w = float(np.sum(cnt * (uy - basis @ c_u) ** 2))
        if sigma <= 1e-12:
            key = (0.0, float(m)) if rss_w <= eps_zero else (1.0, rss_w)
        else:
            key = (0.0, rss_w / (sigma * sigma) + m * log_n)
        if key < best_key:
            best_key = key
            best = (knots, tau_c, c_u, k)

    assert best is not None
    knots, tau_c, u_c, k = best

    if k == 1:
        # Exact cubic degree elevation of a straight line segment (2 -> 4 collinear points).
        knots = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        tau_c = np.linspace(tau_c[0], tau_c[-1], 4, dtype=np.float64)
        u_c = np.linspace(u_c[0], u_c[-1], 4, dtype=np.float64)
        k = 3
    elif k == 2:
        # Exact cubic degree elevation of a quadratic Bezier curve (Farin 2002): identical path.
        knots = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        t0, t1, t2 = tau_c
        u0, u1, u2 = u_c
        tau_c = np.array(
            [t0, (t0 + 2.0 * t1) / 3.0, (2.0 * t1 + t2) / 3.0, t2],
            dtype=np.float64,
        )
        u_c = np.array(
            [u0, (u0 + 2.0 * u1) / 3.0, (2.0 * u1 + u2) / 3.0, u2],
            dtype=np.float64,
        )
        k = 3

    spl_x = BSpline(knots, tau_c * kx, k)
    spl_y = BSpline(knots, u_c * ky, k)
    return spl_x, spl_y, tau_c, u_c


def check_flank_ceiling(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    tau_path: FloatArray,
    u_path: FloatArray,
) -> float:
    """Measure maximum height excursion outside the observed range ``[min(u_obs), max(u_obs)]``.

    By the B-spline convex-hull property and range-bounded control points, this is ``<= 0``
    (up to float64 rounding) on every curve, including discontinuous step jumps.
    """
    _ = tau_obs, tau_path
    uy = np.asarray(u_obs, dtype=np.float64)
    up = np.asarray(u_path, dtype=np.float64)
    return float(max(np.max(up) - np.max(uy), np.min(uy) - np.min(up)))
