"""Continuous non-negative Analog Object and Valley of Uncertainty on [0, 1].

Constructs the canonical G-invariant continuous curve ``f*(tau) >= 0`` and
adaptive posterior uncertainty corridor ``[lower(tau), upper(tau)]`` in
dimensionless ``(tau, yn)`` coordinates via a three-pass linear precision solve:

1. Pass 1: Global stationary REML smoothing spline over ``LAM_GRID``.
2. Pass 2: Spatially adaptive roughness precision (Yue et al. 2014) + REML
   calibration on the normalized adaptive precision operator.
3. Pass 3: Positivity-enforcing & anti-ringing dimensionless local tension +
   barrier iterations (Renka's tension principle) and Wahba Bayesian posterior
   variance with honest IBM gap uncertainty even on noiseless sparse dots.

Structured identically to the batched PyTorch GPU twin ``gpu_object.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg
from scipy.interpolate import PchipInterpolator

from hadron.gauge import GaugeSlice

MESH_M: int = 128
LAM_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

_RIDGE: float = 1e-9
_ORIGIN_WEIGHT: float = 1e4
_PILOT_LAM_CAP: float = 1e-4
_ZERO_TAIL_TENSION: float = 50.0
_MAX_TENSION_ITERS: int = 6
_CI_Z: float = 1.96


def _hat_basis_matrix(tau: np.ndarray, m: int) -> np.ndarray:
    """Build the ``N x M`` linear hat-basis interpolation matrix on ``linspace(0, 1, M)``."""
    h = 1.0 / (m - 1)
    n = tau.shape[0]
    psi = np.zeros((n, m), dtype=np.float64)
    pos = np.clip(tau / h, 0.0, float(m - 1))
    j = np.minimum(np.floor(pos).astype(np.int64), m - 2)
    frac = pos - j
    rows = np.arange(n, dtype=np.int64)
    psi[rows, j] = 1.0 - frac
    psi[rows, j + 1] = frac
    return psi


def _difference_operators(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 2nd-difference ``H`` ``((M-2) x M)`` and 1st-difference ``D1`` ``((M-1) x M)``."""
    h_mat = np.zeros((m - 2, m), dtype=np.float64)
    idx2 = np.arange(m - 2, dtype=np.int64)
    h_mat[idx2, idx2] = 1.0
    h_mat[idx2, idx2 + 1] = -2.0
    h_mat[idx2, idx2 + 2] = 1.0

    d1_mat = np.zeros((m - 1, m), dtype=np.float64)
    idx1 = np.arange(m - 1, dtype=np.int64)
    d1_mat[idx1, idx1] = -1.0
    d1_mat[idx1, idx1 + 1] = 1.0
    return h_mat, d1_mat


def _safe_cholesky(mat: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor with minimal jitter escalation if near-singular."""
    m = mat.shape[0]
    eye = np.eye(m, dtype=np.float64)
    for jitter in (0.0, 1e-8, 1e-6, 1e-4):
        try:
            a = mat if jitter == 0.0 else mat + jitter * eye
            return linalg.cholesky(a, lower=True, check_finite=False)
        except linalg.LinAlgError:
            continue
    raise linalg.LinAlgError("Precision matrix failed Cholesky factorization.")


def _select_reml(
    psi: np.ndarray,
    w: np.ndarray,
    yn: np.ndarray,
    w_mat: np.ndarray,
    rhs: np.ndarray,
    q_unit: np.ndarray,
    eye_m: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    """Select ``lam`` in ``LAM_GRID`` minimizing exact restricted negative log-likelihood.

    Returns ``(lam_star, f_star, L_star, f_pilot)`` where ``f_pilot`` is the
    solution at ``lam = _PILOT_LAM_CAP`` (if visited in ``LAM_GRID``).
    """
    m = eye_m.shape[0]
    n = yn.shape[0]
    df = max(n - 2, 1)

    best_reml = float("inf")
    best_lam = LAM_GRID[0]
    best_f = np.zeros(m, dtype=np.float64)
    best_l = eye_m
    f_pilot: np.ndarray | None = None

    for lam in LAM_GRID:
        a_mat = w_mat + lam * q_unit + _RIDGE * eye_m
        chol_l = _safe_cholesky(a_mat)
        f = linalg.cho_solve((chol_l, True), rhs, check_finite=False)
        if lam == _PILOT_LAM_CAP:
            f_pilot = f

        logdet = 2.0 * float(np.sum(np.log(np.diag(chol_l))))
        res = psi @ f - yn
        rss_w = float(np.sum(w * (res**2)))
        pen = float(lam * (f @ (q_unit @ f)))
        s2 = max((rss_w + pen) / df, 1e-12)
        reml = df * np.log(s2) + logdet - (m - 2) * np.log(lam)

        if reml < best_reml:
            best_reml = float(reml)
            best_lam = lam
            best_f = f
            best_l = chol_l

    return best_lam, best_f, best_l, f_pilot


@dataclass
class AnalogObject:
    """Continuous non-negative Analog Object and adaptive uncertainty valley on ``[0, 1]``."""

    gauge: GaugeSlice
    grid: np.ndarray
    f: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    sigma: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lam: float
    sigma_eps: float
    sigma_w2: float
    alpha: np.ndarray
    tension: np.ndarray
    min_before_clip: float
    dof_eff: float

    _f_interp: PchipInterpolator = field(init=False, repr=False)
    _lo_interp: PchipInterpolator = field(init=False, repr=False)
    _hi_interp: PchipInterpolator = field(init=False, repr=False)
    _sig_interp: PchipInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # PCHIP preserves monotonicity on each mesh cell, guaranteeing f >= 0 everywhere.
        self._f_interp = PchipInterpolator(self.grid, self.f, extrapolate=False)
        self._lo_interp = PchipInterpolator(self.grid, self.lower, extrapolate=False)
        self._hi_interp = PchipInterpolator(self.grid, self.upper, extrapolate=False)
        self._sig_interp = PchipInterpolator(self.grid, self.sigma, extrapolate=False)

    @property
    def m(self) -> int:
        """Number of mesh nodes on ``[0, 1]``."""
        return int(self.grid.shape[0])

    @property
    def noise_est(self) -> float:
        """Alias for robust normalized observation noise estimate ``sigma_eps``."""
        return float(self.sigma_eps)

    def eval(self, tau_q: float | np.ndarray) -> np.ndarray:
        """Evaluate the continuous non-negative analog object ``f*(tau_q)``."""
        q = np.clip(np.asarray(tau_q, dtype=np.float64), 0.0, 1.0)
        return np.maximum(np.asarray(self._f_interp(q), dtype=np.float64), 0.0)

    def eval_valley(self, tau_q: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the non-negative uncertainty valley ``(lower(tau_q), upper(tau_q))``."""
        q = np.clip(np.asarray(tau_q, dtype=np.float64), 0.0, 1.0)
        lo = np.maximum(np.asarray(self._lo_interp(q), dtype=np.float64), 0.0)
        hi = np.maximum(np.asarray(self._hi_interp(q), dtype=np.float64), lo)
        return lo, hi

    def eval_sigma(self, tau_q: float | np.ndarray) -> np.ndarray:
        """Evaluate the continuous posterior standard deviation ``sigma(tau_q)``."""
        q = np.clip(np.asarray(tau_q, dtype=np.float64), 0.0, 1.0)
        return np.maximum(np.asarray(self._sig_interp(q), dtype=np.float64), 0.0)


def build_object(gauge: GaugeSlice, m: int = MESH_M) -> AnalogObject:
    """Construct the continuous non-negative AnalogObject from a ``GaugeSlice``.

    Parameters
    ----------
    gauge:
        Canonical G-invariant gauge slice from :func:`lib.gauge.make_gauge`.
    m:
        Uniform mesh resolution on ``[0, 1]`` (default ``MESH_M = 128``).
    """
    if m < 8:
        raise ValueError(f"Mesh size m must be >= 8, got {m}.")

    grid = np.linspace(0.0, 1.0, m, dtype=np.float64)
    h = 1.0 / (m - 1)
    eye_m = np.eye(m, dtype=np.float64)

    tau = gauge.tau
    yn = gauge.yn
    n = tau.shape[0]

    psi = _hat_basis_matrix(tau, m)
    h_mat, d1_mat = _difference_operators(m)
    q0 = (1.0 / (h**3)) * (h_mat.T @ h_mat)

    # Pin the origin anchor tightly without introducing singular equality constraints.
    w = np.ones(n, dtype=np.float64)
    if gauge.origin_anchored:
        w[0] = _ORIGIN_WEIGHT

    w_mat = psi.T @ (w[:, None] * psi)
    rhs = psi.T @ (w * yn)

    # ------------------------------------------------------------------
    # Pass 1: Global stationary REML smoothing spline
    # ------------------------------------------------------------------
    lam1, f1_pass, _, f_pilot = _select_reml(psi, w, yn, w_mat, rhs, q0, eye_m)

    # ------------------------------------------------------------------
    # Pass 2: Spatially adaptive roughness (Yue et al. 2014) + REML
    # ------------------------------------------------------------------
    # Use a low-bias pilot when stationary REML oversmoothed a localized peak/kink.
    f_ref = f1_pass if (lam1 <= _PILOT_LAM_CAP or f_pilot is None) else f_pilot
    c = np.abs(h_mat @ f_ref) / (h**2)
    c_scale = max(float(np.median(c)), float(np.percentile(c, 75)) * 0.25, 1e-3)
    alpha = 1.0 / np.sqrt(1.0 + (c / c_scale) ** 2)
    alpha = alpha / float(np.exp(np.mean(np.log(np.maximum(alpha, 1e-12)))))

    q_unit = (1.0 / (h**3)) * ((h_mat * (alpha**2)[:, None]).T @ h_mat)
    lam_star, f_adapt, chol_adapt, _ = _select_reml(psi, w, yn, w_mat, rhs, q_unit, eye_m)
    q_adapt = lam_star * q_unit

    # Effective degrees of freedom and robust noise scale on measured dots.
    v_mat = linalg.solve_triangular(chol_adapt, psi.T, lower=True, check_finite=False)
    s_diag = w * np.sum(v_mat**2, axis=0)
    meas_slice = slice(1, None) if gauge.origin_anchored else slice(None)
    res_meas = (psi @ f_adapt - yn)[meas_slice]
    n_meas = int(res_meas.shape[0])
    dof_meas = float(np.sum(s_diag[meas_slice]))
    dof_eff = float(np.sum(s_diag))
    rss_meas = float(np.sum(res_meas**2))
    sigma_eps = float(np.sqrt(max(rss_meas / max(n_meas - dof_meas, 1.0), 1e-10)))

    # ------------------------------------------------------------------
    # Pass 3: Positivity & anti-ringing dimensionless local tension
    # ------------------------------------------------------------------
    ten = np.zeros(m - 1, dtype=np.float64)
    bar = np.zeros(m, dtype=np.float64)

    # Clamp flat zero/LOD intervals so Gibbs ringing never lifts or dips flat zero tails.
    mids = 0.5 * (grid[:-1] + grid[1:])
    for i in range(n - 1):
        if yn[i] == 0.0 and yn[i + 1] == 0.0:
            mask = (mids >= tau[i] - 1e-12) & (mids <= tau[i + 1] + 1e-12)
            ten[mask] = np.maximum(ten[mask], _ZERO_TAIL_TENSION)

    f = f_adapt
    for it in range(_MAX_TENSION_ITERS):
        t_mat = (1.0 / h) * ((d1_mat * ten[:, None]).T @ d1_mat)
        a_pos = w_mat + q_adapt + t_mat + np.diag(bar) + _RIDGE * eye_m
        chol_pos = _safe_cholesky(a_pos)
        f = linalg.cho_solve((chol_pos, True), rhs, check_finite=False)
        if float(np.min(f)) >= -1e-9:
            break
        neg = f < 0.0
        touch = neg[:-1] | neg[1:]
        ten[touch] = np.where(ten[touch] == 0.0, 1.0, ten[touch] * 4.0)
        bar[neg] += 10.0 * (2.0**it)

    min_before_clip = float(np.min(f))
    f = np.maximum(f, 0.0)

    # ------------------------------------------------------------------
    # Bayesian posterior std with honest IBM gap variance
    # ------------------------------------------------------------------
    j_adapt = float(f @ (q_unit @ f))
    # Continuous Wahba IBM prior scale: J(f) ~ sigma_w^2 * chi^2_{n - 2} (mesh-independent).
    sigma_w2 = max((sigma_eps**2) / lam_star, j_adapt / max(n - 2, 1), 1e-4)
    inv_sig_e2 = 1.0 / max(sigma_eps**2, 1e-8)

    w_bayes = w.copy()
    if gauge.origin_anchored:
        # Cap total origin precision at 1e11 to keep float64 Cholesky well-conditioned.
        w_bayes[0] = min(w_bayes[0], 1e11 / inv_sig_e2)
    w_mat_bayes = psi.T @ (w_bayes[:, None] * psi)

    t_mat_final = (1.0 / h) * ((d1_mat * ten[:, None]).T @ d1_mat)
    a_bayes = (
        inv_sig_e2 * w_mat_bayes
        + (1.0 / sigma_w2) * q_unit
        + (1.0 / sigma_w2) * t_mat_final
        + _RIDGE * eye_m
    )
    chol_b = _safe_cholesky(a_bayes)
    l_inv = linalg.solve_triangular(chol_b, eye_m, lower=True, check_finite=False)
    sigma_post = np.sqrt(np.maximum(np.sum(l_inv**2, axis=0), 0.0))

    lower = np.maximum(0.0, f - _CI_Z * sigma_post)
    upper = f + _CI_Z * sigma_post

    f1 = np.gradient(f, grid)
    f2 = np.gradient(f1, grid)

    return AnalogObject(
        gauge=gauge,
        grid=grid,
        f=f,
        f1=f1,
        f2=f2,
        sigma=sigma_post,
        lower=lower,
        upper=upper,
        lam=float(lam_star),
        sigma_eps=sigma_eps,
        sigma_w2=float(sigma_w2),
        alpha=alpha,
        tension=ten,
        min_before_clip=min_before_clip,
        dof_eff=dof_eff,
    )
