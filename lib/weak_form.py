"""Zero-derivative weak-form differential-algebraic sieve with Weyl Valley-tube bounds.

Evaluates 15 exact integration-by-parts differential-algebraic annihilators using
compactly supported C_c^4 polynomial test functions phi(tau) = ((tau - a)(b - tau))^4
on a 24-window multi-scale bank, certifies compatibility via deterministic Weyl
perturbation bounds over the AnalogObject Valley tube, enforces topological and
algebraic obstruction theorems (4.1, 4.3, 4.4), groups surviving AST candidates
into ranked in-domain equivalence classes, and detects extrapolative bifurcations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from typing import Any, Protocol

import numpy as np

from lib.grammar import (
    ENV_EXP,
    EXP,
    OP_ADD2,
    OP_ATOM,
    OP_MUL_OSC,
    WAVE,
    ASTSpec,
    canonicalize_tokens,
    describe_ast,
)

# ---------------------------------------------------------------------------
# Structural protocols matching sibling modules (gauge.py, object_field.py)
# ---------------------------------------------------------------------------


class GaugeSliceLike(Protocol):
    """Duck-typed protocol for ``lib.gauge.GaugeSlice``."""

    tau: np.ndarray
    yn: np.ndarray
    origin_anchored: bool
    n_total: int
    t_max: float
    y_max: float


class AnalogObjectLike(Protocol):
    """Duck-typed protocol for ``lib.object_field.AnalogObject``."""

    gauge: GaugeSliceLike
    grid: np.ndarray
    f: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    sigma: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    noise_est: float

    def eval(self, tau: np.ndarray) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Constants, quadrature weights, and multi-scale C_c^4 window bank
# ---------------------------------------------------------------------------

WEAK_FORM_FAMILIES: tuple[str, ...] = (
    "line",
    "exp",
    "exp+line",
    "ode_2nd",
    "line+wave",
    "exp+wave",
    "wave+wave",
    "logistic",
    "mm",
    "hill",
    "pow",
    "log",
    "gauss",
    "gamma",
    "gompertz",
)

# Exact Beta(9, 9) = (8!)^2 / 17! = int_0^1 (u(1-u))^8 du for L2 norm of ((tau-a)(b-tau))^4.
_BETA_9_9: float = (factorial(8) ** 2) / factorial(17)

# Multi-scale overlapping window layout: 10 + 7 + 5 + 2 = 24 compact windows on [0, 1].
_WINDOW_SCALE_COUNTS: tuple[tuple[float, int], ...] = (
    (0.25, 10),
    (0.40, 7),
    (0.60, 5),
    (0.85, 2),
)

# Exact strictly-positive n-independent Gregory endpoint quadrature weights (order 4, 6, 8).
_GREGORY_K3: np.ndarray = np.array([9, 28, 23], dtype=np.float64) / 24.0
_GREGORY_K5: np.ndarray = np.array([475, 1902, 1104, 1586, 1413], dtype=np.float64) / 1440.0
_GREGORY_K7: np.ndarray = (
    np.array([36799, 176648, 54851, 177984, 89437, 130936, 119585], dtype=np.float64) / 120960.0
)

_ZERO_TARGET_TOL: float = 1e-7
_SVD_RCOND: float = 1e-10
_COMPAT_FLOOR: float = 1e-4
_GOMPERTZ_MIN_Y: float = 1e-4


def _gregory_weights(n_intervals: int, h: float) -> np.ndarray:
    """Return strictly positive Gregory quadrature weights on ``n_intervals + 1`` nodes."""
    n = n_intervals
    w = np.ones(n + 1, dtype=np.float64)
    if n >= 14:
        end = _GREGORY_K7
        k = 7
    elif n >= 10:
        end = _GREGORY_K5
        k = 5
    elif n >= 6:
        end = _GREGORY_K3
        k = 3
    else:
        w[0] = 0.5
        w[-1] = 0.5
        return w * h
    w[:k] = end
    w[n + 1 - k :] = end[::-1]
    return w * h


@dataclass(frozen=True)
class _WindowBank:
    """Precomputed quadrature-weighted C_c^4 test-function operators on a uniform grid."""

    intervals: tuple[tuple[float, float], ...]
    indices: tuple[tuple[int, int], ...]
    w_sq: np.ndarray  # (m, M) quadrature weights per window
    w_phi0: np.ndarray  # (m, M) w_q * phi
    w_phi1: np.ndarray  # (m, M) w_q * phi'
    w_phi2: np.ndarray  # (m, M) w_q * phi''
    w_phi3: np.ndarray  # (m, M) w_q * phi'''
    w_phi4: np.ndarray  # (m, M) w_q * phi''''
    w_tphi1: np.ndarray  # (m, M) w_q * (t * phi)' = w_q * (phi + t * phi')
    norm_phi1: np.ndarray  # (m,) ||phi'||_L2
    norm_phi2: np.ndarray  # (m,) ||phi''||_L2
    norm_phi3: np.ndarray  # (m,) ||phi'''||_L2
    norm_phi4: np.ndarray  # (m,) ||phi''''||_L2
    norm_tphi1: np.ndarray  # (m,) ||(t * phi)'||_L2
    ip_p0_1: np.ndarray  # (m,) <phi, 1>
    ip_p0_t: np.ndarray  # (m,) <phi, t>


def _eval_cc4_derivatives(
    t: np.ndarray, a: float, b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical unit-L2-normalized ``((t - a)(b - t))^4`` and its 1st..4th derivatives."""
    length = b - a
    u = (t - a) / length
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    u5 = u4 * u
    u6 = u3 * u3
    u7 = u6 * u
    u8 = u4 * u4

    p0 = u4 - 4.0 * u5 + 6.0 * u6 - 4.0 * u7 + u8
    p1 = 4.0 * u3 - 20.0 * u4 + 36.0 * u5 - 28.0 * u6 + 8.0 * u7
    p2 = 12.0 * u2 - 80.0 * u3 + 180.0 * u4 - 168.0 * u5 + 56.0 * u6
    p3 = 24.0 * u - 240.0 * u2 + 720.0 * u3 - 840.0 * u4 + 336.0 * u5
    p4 = 24.0 - 480.0 * u + 2160.0 * u2 - 3360.0 * u3 + 1680.0 * u4

    norm = float(np.sqrt(length * _BETA_9_9))
    inv_l = 1.0 / length
    phi0 = p0 / norm
    phi1 = p1 * (inv_l / norm)
    phi2 = p2 * ((inv_l**2) / norm)
    phi3 = p3 * ((inv_l**3) / norm)
    phi4 = p4 * ((inv_l**4) / norm)
    return phi0, phi1, phi2, phi3, phi4


@lru_cache(maxsize=16)
def _build_window_bank_cached(n_grid: int, t_start: float, t_end: float) -> _WindowBank:
    """Build and cache the 24-window C_c^4 operator bank for a uniform grid."""
    grid = np.linspace(t_start, t_end, n_grid, dtype=np.float64)
    span = t_end - t_start
    h = span / (n_grid - 1)

    raw_windows: list[tuple[float, float]] = []
    for scale, count in _WINDOW_SCALE_COUNTS:
        starts = np.linspace(0.0, 1.0 - scale, count)
        for s in starts:
            raw_windows.append((t_start + float(s) * span, t_start + float(s + scale) * span))

    m = len(raw_windows)
    w_sq = np.zeros((m, n_grid), dtype=np.float64)
    w_phi0 = np.zeros((m, n_grid), dtype=np.float64)
    w_phi1 = np.zeros((m, n_grid), dtype=np.float64)
    w_phi2 = np.zeros((m, n_grid), dtype=np.float64)
    w_phi3 = np.zeros((m, n_grid), dtype=np.float64)
    w_phi4 = np.zeros((m, n_grid), dtype=np.float64)
    w_tphi1 = np.zeros((m, n_grid), dtype=np.float64)

    norm_phi1 = np.zeros(m, dtype=np.float64)
    norm_phi2 = np.zeros(m, dtype=np.float64)
    norm_phi3 = np.zeros(m, dtype=np.float64)
    norm_phi4 = np.zeros(m, dtype=np.float64)
    norm_tphi1 = np.zeros(m, dtype=np.float64)

    intervals: list[tuple[float, float]] = []
    indices: list[tuple[int, int]] = []

    for k, (a_req, b_req) in enumerate(raw_windows):
        i_a = int(np.clip(round((a_req - t_start) / h), 0, n_grid - 5))
        i_b = int(np.clip(round((b_req - t_start) / h), i_a + 4, n_grid - 1))
        a = float(grid[i_a])
        b = float(grid[i_b])
        t_sub = grid[i_a : i_b + 1]
        wq = _gregory_weights(i_b - i_a, h)

        phi0, phi1, phi2, phi3, phi4 = _eval_cc4_derivatives(t_sub, a, b)
        tphi1 = phi0 + t_sub * phi1

        sl = slice(i_a, i_b + 1)
        w_sq[k, sl] = wq
        w_phi0[k, sl] = wq * phi0
        w_phi1[k, sl] = wq * phi1
        w_phi2[k, sl] = wq * phi2
        w_phi3[k, sl] = wq * phi3
        w_phi4[k, sl] = wq * phi4
        w_tphi1[k, sl] = wq * tphi1

        norm_phi1[k] = float(np.sqrt(np.dot(wq, phi1 * phi1)))
        norm_phi2[k] = float(np.sqrt(np.dot(wq, phi2 * phi2)))
        norm_phi3[k] = float(np.sqrt(np.dot(wq, phi3 * phi3)))
        norm_phi4[k] = float(np.sqrt(np.dot(wq, phi4 * phi4)))
        norm_tphi1[k] = float(np.sqrt(np.dot(wq, tphi1 * tphi1)))

        intervals.append((a, b))
        indices.append((i_a, i_b))

    ones = np.ones(n_grid, dtype=np.float64)
    ip_p0_1 = w_phi0 @ ones
    ip_p0_t = w_phi0 @ grid

    return _WindowBank(
        intervals=tuple(intervals),
        indices=tuple(indices),
        w_sq=w_sq,
        w_phi0=w_phi0,
        w_phi1=w_phi1,
        w_phi2=w_phi2,
        w_phi3=w_phi3,
        w_phi4=w_phi4,
        w_tphi1=w_tphi1,
        norm_phi1=norm_phi1,
        norm_phi2=norm_phi2,
        norm_phi3=norm_phi3,
        norm_phi4=norm_phi4,
        norm_tphi1=norm_tphi1,
        ip_p0_1=ip_p0_1,
        ip_p0_t=ip_p0_t,
    )


def _get_window_bank(grid: np.ndarray) -> _WindowBank:
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size < 8:
        raise ValueError(f"Expected 1D uniform grid with >= 8 points, got shape {g.shape}")
    diffs = np.diff(g)
    if not np.allclose(diffs, diffs[0], rtol=1e-4, atol=1e-8) or diffs[0] <= 0.0:
        raise ValueError("AnalogObject.grid must be strictly increasing and uniform")
    return _build_window_bank_cached(int(g.size), float(g[0]), float(g[-1]))


def _compute_support_weights(bank: _WindowBank, taus: np.ndarray) -> np.ndarray:
    """Downweight windows lacking dot support while retaining >= 6 active equations."""
    obs = np.asarray(taus, dtype=np.float64)
    m = len(bank.intervals)
    counts = np.zeros(m, dtype=np.int64)
    for k, (a, b) in enumerate(bank.intervals):
        counts[k] = int(np.sum((obs >= a - 1e-12) & (obs <= b + 1e-12)))

    n_supported = int(np.sum(counts >= 1))
    weights = np.ones(m, dtype=np.float64)
    if n_supported >= 6:
        weights[counts == 0] = 0.0
        weights[counts == 1] = 0.5
    else:
        # Very sparse observations: keep zero-dot windows lightly weighted so the
        # system stays overdetermined while Valley width inflates delta_tube.
        weights[counts == 0] = 0.25
        weights[counts == 1] = 0.65
    return weights


# ---------------------------------------------------------------------------
# Weak-form inner products, subspace angles, and Weyl Valley-tube bounds
# ---------------------------------------------------------------------------


@dataclass
class FamilyVerdict:
    """Weak-form compatibility verdict for a single differential-algebraic family."""

    family: str
    residual: float
    delta_tube: float
    compatible: bool
    subtag: str | None = None


@dataclass(frozen=True)
class _CurveInnerProducts:
    """All weak-form inner products evaluated on one curve ``y``."""

    ip_p0_1: np.ndarray
    ip_p0_t: np.ndarray
    ip_p0_y: np.ndarray
    ip_p0_y2: np.ndarray
    ip_p0_ty: np.ndarray
    ip_p0_ylny: np.ndarray | None
    ip_p1_y: np.ndarray
    ip_p1_y2: np.ndarray
    ip_p2_y: np.ndarray
    ip_p3_y: np.ndarray
    ip_p4_y: np.ndarray
    ip_tp1_y: np.ndarray
    win_l2_y: np.ndarray
    win_l2_yc: np.ndarray


def _compute_inner_products(
    bank: _WindowBank,
    grid: np.ndarray,
    y: np.ndarray,
    include_gompertz: bool,
) -> _CurveInnerProducts:
    y2 = y * y
    ty = grid * y
    yc = y - float(np.mean(y))
    ip_ylny: np.ndarray | None = None
    if include_gompertz:
        y_pos = np.maximum(y, _GOMPERTZ_MIN_Y)
        ip_ylny = bank.w_phi0 @ (y_pos * np.log(y_pos))

    return _CurveInnerProducts(
        ip_p0_1=bank.ip_p0_1,
        ip_p0_t=bank.ip_p0_t,
        ip_p0_y=bank.w_phi0 @ y,
        ip_p0_y2=bank.w_phi0 @ y2,
        ip_p0_ty=bank.w_phi0 @ ty,
        ip_p0_ylny=ip_ylny,
        ip_p1_y=bank.w_phi1 @ y,
        ip_p1_y2=bank.w_phi1 @ y2,
        ip_p2_y=bank.w_phi2 @ y,
        ip_p3_y=bank.w_phi3 @ y,
        ip_p4_y=bank.w_phi4 @ y,
        ip_tp1_y=bank.w_tphi1 @ y,
        win_l2_y=np.sqrt(np.maximum(bank.w_sq @ y2, 0.0)),
        win_l2_yc=np.sqrt(np.maximum(bank.w_sq @ (yc * yc), 0.0)),
    )


def _family_system(
    family: str,
    ip: _CurveInnerProducts,
    bank: _WindowBank,
    support_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row-equilibrated ``(g, M)`` for ``family``."""
    if family == "line":
        w = support_w / bank.norm_phi2
        return w * ip.ip_p2_y, np.empty((w.size, 0), dtype=np.float64)
    if family == "exp":
        w = support_w / bank.norm_phi2
        return w * ip.ip_p2_y, (w[:, None] * ip.ip_p1_y[:, None])
    if family == "exp+line":
        w = support_w / bank.norm_phi2
        cols = np.column_stack((ip.ip_p1_y, ip.ip_p0_1))
        return w * ip.ip_p2_y, w[:, None] * cols
    if family == "ode_2nd":
        # y'' + c1*y' + c0*y = d  =>  <phi'', y> = c1*<phi', y> + c0*(-<phi, y>) + d*<phi, 1>
        w = support_w / bank.norm_phi2
        cols = np.column_stack((ip.ip_p1_y, -ip.ip_p0_y, ip.ip_p0_1))
        return w * ip.ip_p2_y, w[:, None] * cols
    if family == "line+wave":
        w = support_w / bank.norm_phi2
        cols = np.column_stack((ip.ip_p0_y, ip.ip_p0_t, ip.ip_p0_1))
        return w * ip.ip_p2_y, w[:, None] * cols
    if family == "exp+wave":
        w = support_w / bank.norm_phi3
        cols = np.column_stack((ip.ip_p2_y, ip.ip_p1_y, ip.ip_p0_y, ip.ip_p0_1))
        return w * ip.ip_p3_y, w[:, None] * cols
    if family == "wave+wave":
        w = support_w / bank.norm_phi4
        cols = np.column_stack((ip.ip_p2_y, ip.ip_p0_y, ip.ip_p0_1))
        return w * ip.ip_p4_y, w[:, None] * cols
    if family == "logistic":
        w = support_w / bank.norm_phi1
        cols = np.column_stack((ip.ip_p0_1, ip.ip_p0_y, ip.ip_p0_y2))
        return w * (-ip.ip_p1_y), w[:, None] * cols
    if family == "mm":
        w = support_w / bank.norm_phi1
        cols = np.column_stack((ip.ip_p1_y2, ip.ip_p0_1, ip.ip_p0_y))
        return w * (-ip.ip_p1_y), w[:, None] * cols
    if family == "hill":
        w = support_w / bank.norm_tphi1
        cols = np.column_stack((ip.ip_p0_1, ip.ip_p0_y, ip.ip_p0_y2))
        return w * (-ip.ip_tp1_y), w[:, None] * cols
    if family == "pow":
        w = support_w / bank.norm_tphi1
        cols = np.column_stack((ip.ip_p1_y, ip.ip_p0_y, ip.ip_p0_1))
        return w * (-ip.ip_tp1_y), w[:, None] * cols
    if family == "log":
        w = support_w / bank.norm_tphi1
        cols = np.column_stack((ip.ip_p1_y, ip.ip_p0_1))
        return w * (-ip.ip_tp1_y), w[:, None] * cols
    if family == "gauss":
        w = support_w / bank.norm_phi1
        cols = np.column_stack((ip.ip_p0_ty, ip.ip_p0_y, ip.ip_p0_t, ip.ip_p0_1))
        return w * (-ip.ip_p1_y), w[:, None] * cols
    if family == "gamma":
        w = support_w / bank.norm_tphi1
        cols = np.column_stack((ip.ip_p0_y, ip.ip_p0_ty, ip.ip_p0_t, ip.ip_p0_1))
        return w * (-ip.ip_tp1_y), w[:, None] * cols
    if family == "gompertz":
        assert ip.ip_p0_ylny is not None
        w = support_w / bank.norm_phi1
        cols = np.column_stack((ip.ip_p0_ylny, ip.ip_p0_y))
        return w * (-ip.ip_p1_y), w[:, None] * cols
    raise ValueError(f"Unknown weak-form family: {family!r}")


def _subspace_sin_theta(
    g: np.ndarray,
    m_mat: np.ndarray,
    g_dim: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute scale-invariant subspace angle ``sin(theta)`` between ``g`` and ``col(M)``.

    Returns ``(sin_theta, g_norm, active_col_mask, active_col_norms)``.
    Safely handles exact-zero targets (e.g., linear curves where ``<phi'', y> = 0``).
    """
    g_norm = float(np.linalg.norm(g))
    if g_norm <= _ZERO_TARGET_TOL * max(g_dim, 1e-12):
        col_norms = (
            np.linalg.norm(m_mat, axis=0)
            if m_mat.shape[1] > 0
            else np.empty(0, dtype=np.float64)
        )
        frob = float(np.linalg.norm(col_norms))
        active = col_norms > 1e-12 * max(frob, 1e-12)
        return 0.0, g_norm, active, col_norms[active]

    if m_mat.shape[1] == 0:
        # Pure annihilator ("line"): normalized against natural dimensional scale.
        res = float(np.clip(g_norm / max(g_dim, 1e-12), 0.0, 1.0))
        return res, g_norm, np.empty(0, dtype=bool), np.empty(0, dtype=np.float64)

    col_norms = np.linalg.norm(m_mat, axis=0)
    frob = float(np.linalg.norm(col_norms))
    active = col_norms > 1e-12 * max(frob, 1e-12)
    if not np.any(active):
        return 1.0, g_norm, active, np.empty(0, dtype=np.float64)

    active_norms = col_norms[active]
    m_unit = m_mat[:, active] / active_norms
    g_unit = g / max(g_norm, 1e-12)

    u, s, _ = np.linalg.svd(m_unit, full_matrices=False)
    rank = int(np.sum(s > _SVD_RCOND * s[0])) if s.size > 0 and s[0] > 0.0 else 0
    if rank == 0:
        return 1.0, g_norm, active, active_norms

    u_r = u[:, :rank]
    proj = u_r @ (u_r.T @ g_unit)
    sin_theta = float(np.linalg.norm(g_unit - proj))
    return float(np.clip(sin_theta, 0.0, 1.0)), g_norm, active, active_norms


def _ode_2nd_discriminant_rel(g: np.ndarray, m_mat: np.ndarray) -> float | None:
    """Return normalized discriminant ``(c1^2 - 4*c0) / (c1^2 + 4*|c0|)`` for ``ode_2nd``.

    Returns ``None`` if the 3-column design matrix is numerically rank-deficient
    (e.g., on a single exponential or straight line where 2nd-order roots are non-unique).
    """
    col_norms = np.linalg.norm(m_mat, axis=0)
    if col_norms.size != 3:
        return None
    if float(np.min(col_norms)) <= 1e-12 * max(float(np.max(col_norms)), 1e-12):
        return None
    m_unit = m_mat / col_norms
    u, s, vt = np.linalg.svd(m_unit, full_matrices=False)
    if s.size < 3 or s[0] <= 0.0 or s[2] < 1e-5 * s[0]:
        return None
    x_unit = vt.T @ ((u.T @ g) / s)
    x_phys = x_unit / col_norms
    c1 = float(x_phys[0])
    c0 = float(x_phys[1])
    disc = c1 * c1 - 4.0 * c0
    denom = c1 * c1 + 4.0 * abs(c0) + 1e-12
    return disc / denom


def _build_valley_perturbations(obj: AnalogObjectLike) -> list[np.ndarray]:
    """Build deterministic boundary and smooth wave perturbations inside the Valley tube."""
    grid = np.asarray(obj.grid, dtype=np.float64)
    f = np.asarray(obj.f, dtype=np.float64)
    sigma = np.maximum(np.asarray(obj.sigma, dtype=np.float64), 0.0)
    lower = np.asarray(obj.lower, dtype=np.float64)
    upper = np.asarray(obj.upper, dtype=np.float64)

    span = float(grid[-1] - grid[0])
    u = (grid - grid[0]) / max(span, 1e-12)
    sin1 = np.sin(np.pi * u)
    sin2 = np.sin(2.0 * np.pi * u)
    cos2 = np.cos(2.0 * np.pi * u)

    return [
        upper,
        lower,
        np.clip(f + sigma * sin1, lower, upper),
        np.clip(f - sigma * sin1, lower, upper),
        np.clip(f + sigma * sin2, lower, upper),
        np.clip(f - sigma * sin2, lower, upper),
        np.clip(f + sigma * cos2, lower, upper),
        np.clip(f - sigma * cos2, lower, upper),
    ]


def evaluate_weak_forms(obj: AnalogObjectLike) -> dict[str, FamilyVerdict]:
    """Evaluate all 15 zero-derivative weak-form identities and Weyl Valley-tube bounds."""
    grid = np.asarray(obj.grid, dtype=np.float64)
    f = np.asarray(obj.f, dtype=np.float64)
    bank = _get_window_bank(grid)
    support_w = _compute_support_weights(bank, obj.gauge.tau)

    # Active grid mask for domain-restricted families (Gompertz requires y > 1e-4 on support).
    active_grid = np.zeros(grid.size, dtype=bool)
    for k, (i_a, i_b) in enumerate(bank.indices):
        if support_w[k] > 0.0:
            active_grid[i_a : i_b + 1] = True
    gompertz_valid = bool(np.any(active_grid) and float(np.min(f[active_grid])) > _GOMPERTZ_MIN_Y)

    ip0 = _compute_inner_products(bank, grid, f, include_gompertz=gompertz_valid)
    perturbations = _build_valley_perturbations(obj)
    ips_pert = [
        _compute_inner_products(bank, grid, yp, include_gompertz=gompertz_valid)
        for yp in perturbations
    ]

    # Natural dimensional scales for zero-target detection and pure annihilators.
    g_dim_y = float(np.linalg.norm(support_w * ip0.win_l2_y))
    g_dim_yc = float(np.linalg.norm(support_w * ip0.win_l2_yc))
    g_dim_line = g_dim_yc if g_dim_yc > 1e-8 * max(g_dim_y, 1e-12) else max(g_dim_y, 1e-12)

    verdicts: dict[str, FamilyVerdict] = {}

    for family in WEAK_FORM_FAMILIES:
        if family == "gompertz" and not gompertz_valid:
            verdicts[family] = FamilyVerdict(
                family=family,
                residual=1.0,
                delta_tube=0.0,
                compatible=False,
                subtag="domain_invalid",
            )
            continue

        g0, m0 = _family_system(family, ip0, bank, support_w)
        g_dim = g_dim_line if family == "line" else g_dim_y
        sin_theta, g_norm, active_cols, active_norms = _subspace_sin_theta(g0, m0, g_dim)

        # Weyl Valley-tube perturbation bound across all deterministic Valley perturbations.
        delta_tube = 0.0
        target_is_zero = g_norm <= _ZERO_TARGET_TOL * max(g_dim, 1e-12)
        g_scale = max(g_dim, 1e-12) if (family == "line" or target_is_zero) else max(g_norm, 1e-12)

        for ip_p in ips_pert:
            gp, mp = _family_system(family, ip_p, bank, support_w)
            dg = (gp - g0) / g_scale

            if family == "line":
                delta_p = float(np.linalg.norm(dg))
            else:
                if active_norms.size > 0:
                    dm = (mp[:, active_cols] - m0[:, active_cols]) / active_norms
                    aug_diff = np.column_stack((dm, dg))
                    weyl_norm = float(np.linalg.svd(aug_diff, compute_uv=False)[0])
                else:
                    weyl_norm = float(np.linalg.norm(dg))
                sin_p, _, _, _ = _subspace_sin_theta(gp, mp, g_dim)
                delta_p = max(weyl_norm, abs(sin_p - sin_theta))

            if delta_p > delta_tube:
                delta_tube = delta_p

        delta_tube = float(np.clip(delta_tube, 0.0, 1.0))
        compatible = bool(sin_theta <= max(delta_tube, _COMPAT_FLOOR))

        subtag: str | None = None
        if family == "ode_2nd" and compatible:
            disc0 = _ode_2nd_discriminant_rel(g0, m0)
            if disc0 is None:
                subtag = "degenerate"
            else:
                pert_discs = []
                for ip_p in ips_pert:
                    gp, mp = _family_system("ode_2nd", ip_p, bank, support_w)
                    dp = _ode_2nd_discriminant_rel(gp, mp)
                    if dp is not None:
                        pert_discs.append(dp)
                if disc0 > 1e-3 and all(dp > 0.0 for dp in pert_discs):
                    subtag = "biexp"
                elif disc0 < -1e-3 and all(dp < 0.0 for dp in pert_discs):
                    subtag = "oscillatory"
                elif abs(disc0) <= 1e-3:
                    subtag = "critical"
                else:
                    subtag = "ambiguous"

        verdicts[family] = FamilyVerdict(
            family=family,
            residual=float(sin_theta),
            delta_tube=delta_tube,
            compatible=compatible,
            subtag=subtag,
        )

    return verdicts


# ---------------------------------------------------------------------------
# Theorem 4.1: Topological interior-extremum detector
# ---------------------------------------------------------------------------


def has_certified_extremum(obj: AnalogObjectLike) -> bool:
    """Return True iff ``f*`` has an interior peak or trough exceeding Valley uncertainty.

    Certifies an interior extremum at index ``i`` (``0 < i < M - 1``) when its
    topological prominence strictly exceeds ``2.0 * max(sigma[i], noise_est)``
    (with a tiny ``1e-6`` numerical floor against floating-point jitter).
    """
    f = np.asarray(obj.f, dtype=np.float64)
    sigma = np.maximum(np.asarray(obj.sigma, dtype=np.float64), 0.0)
    noise_est = max(float(getattr(obj, "noise_est", getattr(obj, "sigma_eps", 0.0))), 0.0)
    n = f.size
    if n < 3:
        return False

    for i in range(1, n - 1):
        val = f[i]
        threshold = 2.0 * max(float(sigma[i]), noise_est, 1e-6)

        # Interior peak check (allows flat plateaus via >=).
        if val >= f[i - 1] and val >= f[i + 1] and (val > f[i - 1] or val > f[i + 1]):
            left_min = val
            for j in range(i - 1, -1, -1):
                if f[j] > val:
                    break
                if f[j] < left_min:
                    left_min = f[j]
            right_min = val
            for j in range(i + 1, n):
                if f[j] > val:
                    break
                if f[j] < right_min:
                    right_min = f[j]
            prominence = min(val - left_min, val - right_min)
            if prominence > threshold:
                return True

        # Interior trough check (allows flat plateaus via <=).
        if val <= f[i - 1] and val <= f[i + 1] and (val < f[i - 1] or val < f[i + 1]):
            left_max = val
            for j in range(i - 1, -1, -1):
                if f[j] < val:
                    break
                if f[j] > left_max:
                    left_max = f[j]
            right_max = val
            for j in range(i + 1, n):
                if f[j] < val:
                    break
                if f[j] > right_max:
                    right_max = f[j]
            prominence = min(left_max - val, right_max - val)
            if prominence > threshold:
                return True

    return False


# ---------------------------------------------------------------------------
# Candidate verification, equivalence-class clustering, bifurcation detection
# ---------------------------------------------------------------------------

_BIEXP_TOKENS: tuple[int, ...] = (OP_ADD2, EXP, EXP)
_OSC_2ND_TOKENS: frozenset[tuple[int, ...]] = frozenset(
    {
        (OP_ATOM, WAVE),
        (OP_MUL_OSC, ENV_EXP, WAVE),
    }
)


def _check_candidate(
    spec: ASTSpec,
    score: float,
    verdicts: dict[str, FamilyVerdict],
    extremum: bool,
    n_dots: int,
    is_switched: bool,
) -> tuple[bool, list[str], list[str], bool]:
    """Apply Theorems 4.1, 4.3, 4.4 and weak-form verification to one candidate."""
    reasons: list[str] = []
    warnings: list[str] = []

    # Theorem 4.4: C^inf single-segment smoothness vs C^0 kink switch obstruction.
    if is_switched:
        reasons.append(
            "Theorem 4.4 (C^inf vs C^0 obstruction): certified slope discontinuity requires "
            "a piecewise switched regime (⧺)"
        )

    # Theorem 4.1: Monotonicity obstruction.
    if extremum and spec.must_be_monotone:
        reasons.append(
            f"Theorem 4.1 (monotonicity obstruction): certified interior extremum rules out "
            f"strictly monotone family '{spec.tree}'"
        )

    # Theorem 4.3: Prony / algebraic sample-count underdetermination flag.
    underdetermined = n_dots < spec.min_dots
    if underdetermined:
        warnings.append(
            f"Theorem 4.3 (underdetermined): n_dots={n_dots} < min_dots={spec.min_dots}"
        )

    # Weyl weak-form compatibility + ode_2nd discriminant sign check.
    if spec.weak_form_family is not None:
        verdict = verdicts[spec.weak_form_family]
        if not verdict.compatible:
            reasons.append(
                f"Weyl weak-form obstruction ({verdict.family}): "
                f"residual={verdict.residual:.4g} > delta_tube={verdict.delta_tube:.4g}"
            )
        elif verdict.family == "ode_2nd":
            if spec.tokens == _BIEXP_TOKENS and verdict.subtag == "oscillatory":
                reasons.append(
                    "ode_2nd discriminant obstruction: certified negative discriminant "
                    "(oscillatory) rules out real bi-exponential"
                )
            elif spec.tokens in _OSC_2ND_TOKENS and verdict.subtag == "biexp":
                reasons.append(
                    "ode_2nd discriminant obstruction: certified positive discriminant "
                    "(biexp) rules out oscillatory wave"
                )
            elif spec.tokens == (OP_ATOM, WAVE) and not verdicts["line+wave"].compatible:
                lw = verdicts["line+wave"]
                reasons.append(
                    f"Undamped wave obstruction (line+wave): certified nonzero damping "
                    f"(residual={lw.residual:.4g} > delta_tube={lw.delta_tube:.4g}) "
                    "rules out pure undamped wave"
                )
    else:
        warnings.append("No small linear weak-form annihilator; verified by structural bounds only")

    return len(reasons) == 0, reasons, warnings, underdetermined


def _group_into_equivalence_classes(survivors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster Valley-compatible survivors into ranked in-domain equivalence classes.

    Stratifies first by well-determined vs underdetermined (Theorem 4.3), then by
    parsimony tier: linear (``param_count == 2``) occupies its own minimal tier,
    while nonlinear candidates within ``+1`` parameter of a class's minimal
    complexity and with competitive scores share an in-domain equivalence class.
    """
    if not survivors:
        return []

    ordered = sorted(
        survivors,
        key=lambda item: (
            item["underdetermined"],
            item["param_count"],
            -item["score"],
            item["weak_form_residual"] if item["weak_form_residual"] is not None else 1.0,
        ),
    )

    classes: list[dict[str, Any]] = []
    remaining = list(ordered)

    while remaining:
        anchor = remaining.pop(0)
        anchor_underdet = anchor["underdetermined"]
        anchor_p = anchor["param_count"]
        max_p = anchor_p if anchor_p <= 2 else anchor_p + 1

        group = [anchor]
        leftover: list[dict[str, Any]] = []
        for cand in remaining:
            if cand["underdetermined"] == anchor_underdet and cand["param_count"] <= max_p:
                group.append(cand)
            else:
                leftover.append(cand)

        # Sort members inside the equivalence class by Stage I score descending, then complexity.
        group.sort(
            key=lambda item: (
                -item["score"],
                item["param_count"],
                item["weak_form_residual"] if item["weak_form_residual"] is not None else 1.0,
            )
        )
        asymptotic_classes = sorted({m["asymptotic_class"] for m in group})
        classes.append(
            {
                "rank": len(classes),
                "underdetermined": anchor_underdet,
                "min_param_count": min(m["param_count"] for m in group),
                "max_param_count": max(m["param_count"] for m in group),
                "asymptotic_classes": asymptotic_classes,
                "members": group,
            }
        )
        remaining = leftover

    return classes


def verify_and_group_candidates(
    candidates: Sequence[tuple[Sequence[int], float]],
    obj: AnalogObjectLike,
    is_switched: bool = False,
) -> dict[str, Any]:
    """Verify Stage I AST candidates against weak forms and obstruction theorems.

    Applies Theorem 4.1 (monotonicity obstruction), Theorem 4.3 (Prony ``min_dots``
    underdetermination flag), Theorem 4.4 (``C^inf`` vs ``C^0`` switch obstruction),
    and Weyl Valley-tube weak-form compatibility. Groups surviving candidates into
    ranked in-domain equivalence classes and detects extrapolative bifurcations when
    the top equivalence class spans multiple distinct ``asymptotic_class`` behaviors.
    """
    verdicts = evaluate_weak_forms(obj)
    extremum = has_certified_extremum(obj)
    n_dots = int(obj.gauge.n_total)

    # Canonicalize and deduplicate candidate ASTs, keeping highest score per canonical tree.
    deduped: dict[tuple[int, ...], float] = {}
    for raw_tokens, raw_score in candidates:
        canonical = canonicalize_tokens(raw_tokens)
        score = float(raw_score)
        if canonical not in deduped or score > deduped[canonical]:
            deduped[canonical] = score

    survivors: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for canonical, score in sorted(deduped.items(), key=lambda kv: -kv[1]):
        spec = describe_ast(canonical)
        ok, reasons, warnings, underdetermined = _check_candidate(
            spec=spec,
            score=score,
            verdicts=verdicts,
            extremum=extremum,
            n_dots=n_dots,
            is_switched=is_switched,
        )
        wf_verdict = verdicts[spec.weak_form_family] if spec.weak_form_family is not None else None
        if ok:
            survivors.append(
                {
                    "tokens": spec.tokens,
                    "tree": spec.tree,
                    "skeleton": spec.skeleton,
                    "ode_skeleton": spec.ode_skeleton,
                    "autonomy": spec.autonomy,
                    "asymptotic_class": spec.asymptotic_class,
                    "score": score,
                    "param_count": spec.param_count,
                    "min_dots": spec.min_dots,
                    "weak_form_family": spec.weak_form_family,
                    "weak_form_residual": wf_verdict.residual if wf_verdict is not None else None,
                    "weak_form_delta_tube": (
                        wf_verdict.delta_tube if wf_verdict is not None else None
                    ),
                    "weak_form_subtag": wf_verdict.subtag if wf_verdict is not None else None,
                    "underdetermined": underdetermined,
                    "warnings": warnings,
                }
            )
        else:
            rejected.append(
                {
                    "tokens": spec.tokens,
                    "tree": spec.tree,
                    "score": score,
                    "reasons": reasons,
                }
            )

    equivalence_classes = _group_into_equivalence_classes(survivors)

    extrapolation_bifurcation = False
    bifurcation_classes: list[str] = []
    bifurcation_explanation = ""

    if equivalence_classes:
        top_class = equivalence_classes[0]
        bifurcation_classes = list(top_class["asymptotic_classes"])
        if len(bifurcation_classes) > 1:
            extrapolation_bifurcation = True
            member_summary = ", ".join(
                f"{m['tree']} ({m['asymptotic_class']})" for m in top_class["members"]
            )
            bifurcation_explanation = (
                "Extrapolative bifurcation detected: top in-domain equivalence class contains "
                f"Valley-compatible models with distinct large-t asymptotics "
                f"{bifurcation_classes}: {member_summary}."
            )
        else:
            cls_label = bifurcation_classes[0] if bifurcation_classes else "none"
            bifurcation_explanation = (
                f"No extrapolative bifurcation: top equivalence class agrees on "
                f"asymptotic class '{cls_label}'."
            )
    elif is_switched:
        bifurcation_explanation = (
            "All single-segment C^inf candidates rejected by Theorem 4.4; "
            "segment curve at detected kinks and evaluate piecewise regimes (⧺)."
        )
    else:
        bifurcation_explanation = "No surviving candidates inside the Valley tube."

    return {
        "verdicts": verdicts,
        "has_certified_extremum": extremum,
        "is_switched": bool(is_switched),
        "requires_switched_regime": bool(is_switched),
        "n_dots": n_dots,
        "equivalence_classes": equivalence_classes,
        "survivors": survivors,
        "rejected": rejected,
        "extrapolation_bifurcation": extrapolation_bifurcation,
        "bifurcation_asymptotic_classes": bifurcation_classes,
        "bifurcation_explanation": bifurcation_explanation,
    }
