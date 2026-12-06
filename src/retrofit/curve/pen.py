"""Shape-preserving curve pens, flank-ray ceiling verification, and data-driven noise estimation."""

import math
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator

from retrofit.types import FloatArray


class PenKind(StrEnum):
    """Admissible shape-preserving curve construction rule."""

    BSPLINE = "bspline"
    FILLET = "fillet"
    PCHIP = "pchip"


def schoenberg_bspline_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    degree: int = 3,
    refine: int = 1,
    n_fine: int = 512,
    return_splines: bool = False,
) -> Any:
    """Construct a Schoenberg variation-diminishing B-spline path in (tau, u).

    With ``return_splines`` it returns the exact parametric splines (tau(q), u(q)) instead of
    a sampled polyline, so geometry can be evaluated without any grid.

    By Schoenberg's theorem (1946), midpoint refinement + chord-length Greville clamped knots
    keeps the resulting curve strictly inside the convex hull of the observations, preserves time
    monotonicity whenever tau_obs is strictly increasing, and never creates spurious extrema.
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

    for _ in range(max(0, int(refine))):
        tx_new = np.empty(2 * tx.size - 1, dtype=np.float64)
        uy_new = np.empty(2 * uy.size - 1, dtype=np.float64)
        tx_new[0::2] = tx
        uy_new[0::2] = uy
        tx_new[1::2] = 0.5 * (tx[:-1] + tx[1:])
        uy_new[1::2] = 0.5 * (uy[:-1] + uy[1:])
        tx, uy = tx_new, uy_new

    n_ctrl = tx.size
    k = max(1, min(int(degree), n_ctrl - 1))

    dq = np.hypot(np.diff(tx), np.diff(uy))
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

    knots = np.concatenate([np.zeros(k + 1), interior, np.ones(k + 1)])
    spl_t = BSpline(knots, tx, k)
    spl_u = BSpline(knots, uy, k)
    if return_splines:
        return spl_t, spl_u

    qf = np.linspace(0.0, 1.0, n_fine, dtype=np.float64)
    tau_fine = np.asarray(spl_t(qf), dtype=np.float64)
    tau_fine[0] = float(tau_obs[0])
    tau_fine[-1] = float(tau_obs[-1])
    u_fine = np.maximum(np.asarray(spl_u(qf), dtype=np.float64), 0.0)

    if not np.all(np.diff(tau_fine) > 0.0):
        raise ValueError("Schoenberg B-spline produced non-monotonic tau_fine")
    return tau_fine, u_fine


def fillet_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    radius_frac: float = 0.35,
    n_fine: int = 512,
) -> tuple[FloatArray, FloatArray]:
    """Construct a C^1 quadratic Bezier corner-fillet polyline inside the convex hull."""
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

    if tx.size == 2:
        w = np.linspace(0.0, 1.0, n_fine, dtype=np.float64)
        tau_fine = tx[0] + w * (tx[1] - tx[0])
        u_fine = np.maximum(uy[0] + w * (uy[1] - uy[0]), 0.0)
        return tau_fine, u_fine

    r = float(np.clip(radius_frac, 0.05, 0.48))
    n = tx.size
    pts = np.column_stack([tx, uy])
    pieces: list[tuple[str, FloatArray, FloatArray, FloatArray | None]] = []
    lengths: list[float] = []

    a_pts = (1.0 - r) * pts[1:-1] + r * pts[:-2]
    b_pts = (1.0 - r) * pts[1:-1] + r * pts[2:]

    pieces.append(("line", pts[0], a_pts[0], None))
    lengths.append(float(np.hypot(*(a_pts[0] - pts[0]))))

    for j in range(n - 2):
        aj, pj, bj = a_pts[j], pts[j + 1], b_pts[j]
        pieces.append(("quad", aj, pj, bj))
        lengths.append(float(np.hypot(*(pj - aj)) + np.hypot(*(bj - pj))))

        end_pt = a_pts[j + 1] if j < n - 3 else pts[-1]
        pieces.append(("line", bj, end_pt, None))
        lengths.append(float(np.hypot(*(end_pt - bj))))

    total_len = max(float(sum(lengths)), 1e-12)
    n_pieces = len(pieces)
    min_sub = 1 if n_fine - 1 < 2 * n_pieces else 2
    sub_counts = np.maximum(
        np.round((n_fine - 1) * np.asarray(lengths, dtype=np.float64) / total_len).astype(np.int64),
        min_sub,
    )
    while int(np.sum(sub_counts)) > (n_fine - 1):
        idx = int(np.argmax(sub_counts))
        if sub_counts[idx] <= min_sub:
            break
        sub_counts[idx] -= 1
    while int(np.sum(sub_counts)) < (n_fine - 1):
        idx = int(np.argmax(lengths))
        sub_counts[idx] += 1

    tau_chunks: list[FloatArray] = []
    u_chunks: list[FloatArray] = []
    for (kind, p0, p1, p2), k_sub in zip(pieces, sub_counts, strict=True):
        w = np.linspace(0.0, 1.0, int(k_sub) + 1, dtype=np.float64)[:-1]
        if kind == "line":
            xy = p0[None, :] + w[:, None] * (p1 - p0)[None, :]
        else:
            assert p2 is not None
            omw = 1.0 - w
            xy = (
                (omw * omw)[:, None] * p0[None, :]
                + (2.0 * w * omw)[:, None] * p1[None, :]
                + (w * w)[:, None] * p2[None, :]
            )
        tau_chunks.append(xy[:, 0])
        u_chunks.append(xy[:, 1])

    tau_chunks.append(np.array([tx[-1]], dtype=np.float64))
    u_chunks.append(np.array([uy[-1]], dtype=np.float64))
    tau_fine = np.concatenate(tau_chunks)
    tau_fine[0] = float(tx[0])
    tau_fine[-1] = float(tx[-1])
    u_fine = np.maximum(np.concatenate(u_chunks), 0.0)

    if not np.all(np.diff(tau_fine) > 0.0):
        raise ValueError("Fillet path produced non-monotonic tau_fine")
    return tau_fine, u_fine


def pchip_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    n_fine: int = 512,
) -> tuple[FloatArray, FloatArray]:
    """Construct a Fritsch-Carlson PCHIP curve sampled proportionally to segment chord length."""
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

    chords = np.hypot(np.diff(tx), np.diff(uy))
    total_chord = max(float(np.sum(chords)), 1e-12)
    n_seg = tx.size - 1
    min_per_seg = 2 if n_fine < 4 * n_seg else 4

    counts = np.maximum(
        np.round((n_fine - 1) * chords / total_chord).astype(np.int64),
        min_per_seg,
    )
    # Trim excess from largest segments so total sample count equals n_fine exactly
    while int(np.sum(counts)) > (n_fine - 1):
        idx = int(np.argmax(counts))
        if counts[idx] <= min_per_seg:
            break
        counts[idx] -= 1
    while int(np.sum(counts)) < (n_fine - 1):
        idx = int(np.argmax(chords))
        counts[idx] += 1

    pieces = [np.linspace(tx[i], tx[i + 1], int(counts[i]), endpoint=False) for i in range(n_seg)]
    pieces.append(np.array([tx[-1]], dtype=np.float64))
    tau_fine = np.concatenate(pieces)

    interp = PchipInterpolator(tx, uy)
    u_fine = np.maximum(np.asarray(interp(tau_fine), dtype=np.float64), 0.0)
    if not np.all(np.diff(tau_fine) > 0.0):
        raise ValueError("PCHIP grid must be strictly increasing in tau")
    return tau_fine, u_fine


def build_pen_path(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    pen: PenKind | str = PenKind.BSPLINE,
    degree: int = 3,
    refine: int = 1,
    radius_frac: float = 0.35,
    n_fine: int = 512,
) -> tuple[FloatArray, FloatArray]:
    """Dispatch path construction to an admissible shape-preserving pen."""
    kind = PenKind(pen)
    if kind is PenKind.BSPLINE:
        return schoenberg_bspline_path(tau_obs, u_obs, degree=degree, refine=refine, n_fine=n_fine)
    if kind is PenKind.FILLET:
        return fillet_path(tau_obs, u_obs, radius_frac=radius_frac, n_fine=n_fine)
    return pchip_path(tau_obs, u_obs, n_fine=n_fine)


def check_flank_ceiling(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    tau_path: FloatArray,
    u_path: FloatArray,
) -> float:
    """Measure maximum violation above the local concave-down flank-ray ceiling (<= 0 is safe).

    Also checks global peak overshoot above max(u_obs).
    """
    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    tp = np.asarray(tau_path, dtype=np.float64)
    up = np.asarray(u_path, dtype=np.float64)

    max_violation = float(np.max(up) - np.max(uy))
    n = tx.size
    if n < 3:
        return max_violation

    dt = np.diff(tx)
    slopes = np.diff(uy) / np.maximum(dt, 1e-12)
    n_seg = slopes.size

    for i in range(n_seg):
        has_left = i >= 1
        has_right = i <= n_seg - 2
        s_seg = float(slopes[i])
        left_concave = has_left and float(slopes[i - 1]) > s_seg
        right_concave = has_right and float(slopes[i + 1]) < s_seg

        use_both = left_concave and right_concave
        use_left_edge = (i == n_seg - 1) and left_concave
        use_right_edge = (i == 0) and right_concave
        if not (use_both or use_left_edge or use_right_edge):
            continue

        mask = (tp >= tx[i]) & (tp <= tx[i + 1])
        if not np.any(mask):
            continue
        t_seg = tp[mask]
        u_seg = up[mask]

        if use_both:
            ceil = np.minimum(
                uy[i] + slopes[i - 1] * (t_seg - tx[i]),
                uy[i + 1] + slopes[i + 1] * (t_seg - tx[i + 1]),
            )
        elif use_left_edge:
            ceil = uy[i] + slopes[i - 1] * (t_seg - tx[i])
        else:
            ceil = uy[i + 1] + slopes[i + 1] * (t_seg - tx[i + 1])

        max_violation = max(max_violation, float(np.max(u_seg - ceil)))

    return max_violation


# Reciprocal of the standard normal quartile Phi^-1(3/4), so MAD of |N(0, sigma^2)| equals sigma.
_NORM_MAD_SCALE = 1.482602218505602
# Wahba (1978) roughness prior scale on [0, 1] x [0, 1]: a unit-amplitude arch sin(pi * tau) has
# integral_0^1 (u'')^2 dtau = pi^4 / 2, giving unit signal-to-prior precision 2 / pi^4.
_WAHBA_PRIOR = 2.0 / (math.pi**4)
# Maximum squared Lagrange weight sum ||w||^2 before uneven spacing makes quadratic interpolation
# noisier than 2-point linear interpolation (purely a function of timestamps tau, never heights u).
_MAX_QUAD_LEVERAGE = 6.0


def estimate_noise(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    *,
    replicate_var: float | None = None,
) -> float:
    """Estimate normalized observation noise sigma robustly on uneven grids without selection bias.

    Uses exact replicate std when replicate measurements are present; otherwise uses leave-one-out
    normalized local polynomial pseudo-residuals (Gasser, Sroka & Jennen-Steinmetz, Biometrika
    1986, 73:625-633). Choosing 3-point quadratic vs 2-point linear weights strictly from the
    timestamp leverage ||w||^2 (never from ``u_obs``) keeps every pseudo-residual distributed as
    |N(0, sigma^2)| on Gaussian noise while reducing smooth-curve bias to O(h^3) on noiseless data.
    """
    if replicate_var is not None and np.isfinite(replicate_var) and replicate_var >= 0.0:
        if replicate_var > 0.0:
            return float(np.clip(math.sqrt(replicate_var), 0.0, 0.25))

    tx = np.asarray(tau_obs, dtype=np.float64)
    uy = np.asarray(u_obs, dtype=np.float64)
    n = tx.size
    if n < 4:
        return 0.02

    res_norm: list[float] = []
    for i in range(1, n - 1):
        cand = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        used_quad = False
        if len(cand) >= 3:
            cand.sort(key=lambda j: abs(float(tx[j] - tx[i])))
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
    return float(np.clip(sigma, 0.0, 0.25))


def whittaker_smoother(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    sigma: float,
    *,
    counts: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Noise-aware cubic-roughness linear smoother (u_smooth, S_matrix) on uneven timestamps.

    Minimizes sum_i ((u_hat_i - u_i) / sigma_i)^2 + (2 / pi^4) * integral (u_hat'')^2 dtau
    (Whittaker 1923; Reinsch 1967; Wahba 1978, JRSS-B 40:364), where sigma_i = sigma / sqrt(m_i)
    for replicate count m_i. Because the second-difference operator annihilates every affine
    function, any straight line is reproduced identically (S @ (a + b * tau) == a + b * tau),
    and ``S`` depends only on (tau_obs, sigma, counts) — never on ``u_obs`` — preserving exact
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

