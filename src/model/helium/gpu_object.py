"""GPU-vectorized PyTorch twin of Retrofit's Continuous Analog Object and Log-Signatures.

Implements exact batched PyTorch mirrors of:

- :mod:`lib.object_field`: Three-pass continuous non-negative Analog Object
  ``f*(tau) >= 0`` and Wahba Bayesian Valley of Uncertainty on ``[0, 1]``:
  1. Pass 1: Global stationary REML smoothing spline over ``LAM_GRID``.
  2. Pass 2: Spatially adaptive roughness precision (Yue et al. 2014) + REML
     calibration on the normalized adaptive precision operator.
  3. Pass 3: Positivity-enforcing and anti-ringing dimensionless local tension
     + barrier iterations (Renka's tension principle), zero-tail LOD clamping,
     and honest Wahba Bayesian posterior standard deviation ``sigma(tau)``.
- :mod:`lib.logsig`: Exact depth-3 Chen-Lyons path signatures and 14D Lyndon
  Hall-bracket log-signatures on the canonical 3-channel path ``[grid, f*, sigma]``.

All linear algebra and depth-3 signature reductions execute in ``float64`` for
exact numerical stability on ill-conditioned biharmonic operators (condition
number ``~1e8`` at ``M = 128``) and full parity with the CPU reference modules,
while casting returned feature tensors to ``float32`` on the input device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

MESH_M: int = 128
N_CHUNKS: int = 32
LOGSIG_DIM_D3: int = 14
LAM_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

_RIDGE: float = 1e-9
_ORIGIN_WEIGHT: float = 1e4
_PILOT_LAM_CAP: float = 1e-4
_ZERO_TAIL_TENSION: float = 50.0
_MAX_TENSION_ITERS: int = 6
_CI_Z: float = 1.96

Signature3 = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

__all__ = [
    "B_LYN",
    "LAM_GRID",
    "LOGSIG_DIM_D3",
    "MESH_M",
    "N_CHUNKS",
    "P_LYN",
    "Signature3",
    "build_object_batch",
    "chen_combine_d3_batch",
    "chunked_logsig_d3_batch",
    "featurize_batch",
    "signature_to_logsig_d3_batch",
    "step_signature_d3_batch",
]


def _build_lyndon_basis_d3() -> tuple[torch.Tensor, torch.Tensor]:
    """Construct the exact ``27 x 8`` depth-3 Lyndon Hall-bracket basis and its left-inverse."""
    e = torch.eye(3, dtype=torch.float64)

    def br11(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a[:, None] * b[None, :] - b[:, None] * a[None, :]

    def br12(a: torch.Tensor, bc: torch.Tensor) -> torch.Tensor:
        return a[:, None, None] * bc[None, :, :] - bc[:, :, None] * a[None, None, :]

    def br21(ab: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return ab[:, :, None] * c[None, None, :] - c[:, None, None] * ab[None, :, :]

    basis_tensors = (
        br12(e[0], br11(e[0], e[1])),  # 001 -> [0, [0, 1]]
        br12(e[0], br11(e[0], e[2])),  # 002 -> [0, [0, 2]]
        br21(br11(e[0], e[1]), e[1]),  # 011 -> [[0, 1], 1]
        br12(e[0], br11(e[1], e[2])),  # 012 -> [0, [1, 2]]
        br21(br11(e[0], e[2]), e[1]),  # 021 -> [[0, 2], 1]
        br21(br11(e[0], e[2]), e[2]),  # 022 -> [[0, 2], 2]
        br12(e[1], br11(e[1], e[2])),  # 112 -> [1, [1, 2]]
        br21(br11(e[1], e[2]), e[2]),  # 122 -> [[1, 2], 2]
    )
    b_lyn = torch.stack([t.reshape(-1) for t in basis_tensors], dim=1).to(dtype=torch.float64)
    p_lyn = torch.linalg.pinv(b_lyn)
    return b_lyn, p_lyn


B_LYN, P_LYN = _build_lyndon_basis_d3()
_P_LYN_T_CPU: torch.Tensor = P_LYN.T.contiguous()


@lru_cache(maxsize=16)
def _get_p_lyn_t(device: torch.device) -> torch.Tensor:
    """Return cached ``27 x 8`` transposed Lyndon pseudoinverse on ``device`` in ``float64``."""
    return _P_LYN_T_CPU.to(device=device, dtype=torch.float64)


@dataclass(frozen=True)
class _MeshOperators:
    """Immutable precomputed mesh tensors for a given ``(m, device)``."""

    grid: torch.Tensor
    mids: torch.Tensor
    eye_m: torch.Tensor
    q0: torch.Tensor
    idx0: torch.Tensor


@lru_cache(maxsize=32)
def _get_mesh_operators(m: int, device: torch.device) -> _MeshOperators:
    """Precompute and cache read-only ``float64`` mesh operators on ``device``."""
    grid = torch.linspace(0.0, 1.0, m, dtype=torch.float64, device=device)
    mids = 0.5 * (grid[:-1] + grid[1:])
    eye_m = torch.eye(m, dtype=torch.float64, device=device)
    idx0 = torch.arange(m, dtype=torch.int64, device=device)

    h = 1.0 / (m - 1)
    h_mat = torch.zeros((m - 2, m), dtype=torch.float64, device=device)
    idx2 = idx0[:-2]
    h_mat[idx2, idx2] = 1.0
    h_mat[idx2, idx2 + 1] = -2.0
    h_mat[idx2, idx2 + 2] = 1.0
    q0 = (1.0 / (h**3)) * (h_mat.T @ h_mat)
    return _MeshOperators(grid=grid, mids=mids, eye_m=eye_m, q0=q0, idx0=idx0)


@dataclass(frozen=True)
class _ChunkPlan:
    """Static gather indices and validity mask for vectorized chunked Chen reductions."""

    step_idx_safe: torch.Tensor
    step_valid: torch.Tensor
    max_steps: int


@lru_cache(maxsize=64)
def _get_chunk_plan(t_len: int, n_chunks: int, device: torch.device) -> _ChunkPlan:
    """Build cached chunk step-gather plan matching ``lib.logsig.chunked_logsig_d3`` edges."""
    edges = torch.round(
        torch.linspace(0.0, float(max(t_len - 1, 0)), n_chunks + 1, dtype=torch.float64)
    ).to(dtype=torch.int64, device=device)
    counts = edges[1:] - edges[:-1]
    max_steps = int(counts.max().item()) if counts.numel() > 0 else 0
    if max_steps <= 0:
        empty_idx = torch.zeros((n_chunks, 0), dtype=torch.int64, device=device)
        empty_valid = torch.zeros((n_chunks, 0), dtype=torch.float64, device=device)
        return _ChunkPlan(step_idx_safe=empty_idx, step_valid=empty_valid, max_steps=0)

    offsets = torch.arange(max_steps, dtype=torch.int64, device=device)
    step_idx = edges[:-1, None] + offsets[None, :]
    step_valid = (offsets[None, :] < counts[:, None]).to(dtype=torch.float64)
    step_idx_safe = step_idx.clamp(0, max(t_len - 2, 0))
    return _ChunkPlan(step_idx_safe=step_idx_safe, step_valid=step_valid, max_steps=max_steps)


def _hat_basis_matrix_batch(
    tau: torch.Tensor,
    mask: torch.Tensor,
    m: int,
) -> torch.Tensor:
    """Build batched ``(B, N, M)`` hat-basis interpolation matrices on ``linspace(0, 1, M)``."""
    bsz, n_max = tau.shape
    h = 1.0 / (m - 1)
    pos = (tau / h).clamp(0.0, float(m - 1))
    j = torch.floor(pos).to(dtype=torch.int64).clamp_max(m - 2)
    frac = pos - j.to(dtype=tau.dtype)

    mask_f = mask.to(dtype=tau.dtype)
    w_left = (1.0 - frac) * mask_f
    w_right = frac * mask_f

    psi = tau.new_zeros((bsz, n_max, m))
    psi.scatter_(2, j.unsqueeze(-1), w_left.unsqueeze(-1))
    psi.scatter_(2, (j + 1).unsqueeze(-1), w_right.unsqueeze(-1))
    return psi


def _adaptive_q_unit_batch(
    alpha: torch.Tensor,
    h: float,
    idx0: torch.Tensor,
) -> torch.Tensor:
    """Build batched ``(B, M, M)`` adaptive roughness matrix ``(1/h^3) H^T diag(alpha^2) H``."""
    bsz, k = alpha.shape
    m = k + 2
    scale = 1.0 / (h**3)
    w = alpha * alpha

    diag0 = w.new_zeros((bsz, m))
    diag0[:, :k] += w
    diag0[:, 1 : k + 1] += 4.0 * w
    diag0[:, 2:] += w
    diag0.mul_(scale)

    diag1 = w.new_zeros((bsz, m - 1))
    diag1[:, :k] -= 2.0 * w
    diag1[:, 1:] -= 2.0 * w
    diag1.mul_(scale)

    diag2 = w * scale

    q_unit = w.new_zeros((bsz, m, m))
    idx1 = idx0[:-1]
    idx2 = idx0[:-2]
    q_unit[:, idx0, idx0] = diag0
    q_unit[:, idx1, idx1 + 1] = diag1
    q_unit[:, idx1 + 1, idx1] = diag1
    q_unit[:, idx2, idx2 + 2] = diag2
    q_unit[:, idx2 + 2, idx2] = diag2
    return q_unit


def _tension_matrix_batch(
    ten: torch.Tensor,
    h: float,
    idx0: torch.Tensor,
) -> torch.Tensor:
    """Build batched ``(B, M, M)`` tension matrix ``(1/h) D1^T diag(ten) D1``."""
    bsz, km1 = ten.shape
    m = km1 + 1
    u = ten * (1.0 / h)

    diag0 = u.new_zeros((bsz, m))
    diag0[:, :-1] += u
    diag0[:, 1:] += u

    t_mat = u.new_zeros((bsz, m, m))
    idx1 = idx0[:-1]
    t_mat[:, idx0, idx0] = diag0
    t_mat[:, idx1, idx1 + 1] = -u
    t_mat[:, idx1 + 1, idx1] = -u
    return t_mat


def _percentile_sorted(sorted_vals: torch.Tensor, q: float) -> torch.Tensor:
    """Exact NumPy-compatible linear-interpolation quantile along ``dim=-1`` of sorted values."""
    k = sorted_vals.shape[-1]
    pos = q * (k - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    if lo == hi:
        return sorted_vals[:, lo]
    return sorted_vals[:, lo] * (1.0 - frac) + sorted_vals[:, hi] * frac


def _safe_cholesky_batch(mat: torch.Tensor, eye_m: torch.Tensor) -> torch.Tensor:
    """Batched lower Cholesky factorization with per-element minimal jitter escalation."""
    chol, info = torch.linalg.cholesky_ex(mat, upper=False)
    failed = info != 0
    if not bool(failed.any()):
        return chol

    orig_shape = mat.shape
    m = orig_shape[-1]
    mat_flat = mat.reshape(-1, m, m)
    chol_flat = chol.reshape(-1, m, m)
    failed_flat = failed.reshape(-1).clone()

    for jitter in (1e-8, 1e-6, 1e-4):
        idx = torch.nonzero(failed_flat, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            break
        sub_mat = mat_flat.index_select(0, idx) + jitter * eye_m
        sub_chol, sub_info = torch.linalg.cholesky_ex(sub_mat, upper=False)
        succeeded = sub_info == 0
        if bool(succeeded.any()):
            ok_idx = idx[succeeded]
            chol_flat.index_copy_(0, ok_idx, sub_chol[succeeded])
            failed_flat.index_fill_(0, ok_idx, False)

    if bool(failed_flat.any()):
        raise torch.linalg.LinAlgError("Precision matrix failed batched Cholesky factorization.")
    return chol_flat.reshape(orig_shape)


def _select_reml_batch(
    psi: torch.Tensor,
    w: torch.Tensor,
    yn: torch.Tensor,
    w_mat: torch.Tensor,
    rhs_col: torch.Tensor,
    q_unit: torch.Tensor,
    df: torch.Tensor,
    eye_m: torch.Tensor,
    *,
    return_chol: bool,
    capture_pilot: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Batched REML selection over ``LAM_GRID`` minimizing exact restricted negative log-likelihood.

    Returns ``(best_lam [B], best_f [B, M], best_l [B, M, M] | None, f_pilot [B, M] | None)``.
    """
    bsz, m, _ = w_mat.shape
    device = w_mat.device
    q_is_shared = q_unit.ndim == 2
    ridge_eye = _RIDGE * eye_m

    best_reml = torch.full((bsz,), float("inf"), dtype=torch.float64, device=device)
    best_lam = torch.full((bsz,), LAM_GRID[0], dtype=torch.float64, device=device)
    best_f = torch.zeros((bsz, m), dtype=torch.float64, device=device)
    best_l = (
        eye_m.unsqueeze(0).expand(bsz, m, m).clone()
        if return_chol
        else None
    )
    f_pilot: torch.Tensor | None = None

    for lam in LAM_GRID:
        a_mat = w_mat + lam * q_unit + ridge_eye
        chol_l = _safe_cholesky_batch(a_mat, eye_m)
        f = torch.cholesky_solve(rhs_col, chol_l, upper=False).squeeze(-1)
        if capture_pilot and lam == _PILOT_LAM_CAP:
            f_pilot = f

        diag_l = torch.diagonal(chol_l, dim1=-2, dim2=-1)
        logdet = 2.0 * torch.log(diag_l).sum(dim=-1)
        res = torch.bmm(psi, f.unsqueeze(-1)).squeeze(-1) - yn
        rss_w = (w * (res * res)).sum(dim=-1)
        if q_is_shared:
            qf = f @ q_unit
        else:
            qf = torch.bmm(q_unit, f.unsqueeze(-1)).squeeze(-1)
        pen = lam * (f * qf).sum(dim=-1)
        s2 = ((rss_w + pen) / df).clamp_min(1e-12)
        reml = df * torch.log(s2) + logdet - (m - 2) * math.log(lam)

        improved = reml < best_reml
        best_reml = torch.where(improved, reml, best_reml)
        best_lam = torch.where(improved, best_lam.new_full((bsz,), lam), best_lam)
        best_f = torch.where(improved.unsqueeze(-1), f, best_f)
        if best_l is not None:
            best_l = torch.where(improved[:, None, None], chol_l, best_l)

    return best_lam, best_f, best_l, f_pilot


def _build_object_batch_f64(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    m: int = MESH_M,
) -> dict[str, torch.Tensor]:
    """Internal ``float64`` batched 3-pass Analog Object and Valley of Uncertainty builder."""
    if m < 8:
        raise ValueError(f"Mesh size m must be >= 8, got {m}.")
    if t.ndim != 2 or y.shape != t.shape or mask.shape != t.shape:
        raise ValueError(
            f"Expected t, y, mask of identical 2D shape [B, N], got "
            f"{tuple(t.shape)}, {tuple(y.shape)}, {tuple(mask.shape)}."
        )
    bsz, n_max = t.shape
    if origin_anchored.ndim != 1 or origin_anchored.shape[0] != bsz:
        raise ValueError(
            f"Expected origin_anchored of shape [{bsz}], got {tuple(origin_anchored.shape)}."
        )

    device = t.device
    ops = _get_mesh_operators(m, device)
    grid = ops.grid
    mids = ops.mids
    eye_m = ops.eye_m
    q0 = ops.q0
    idx0 = ops.idx0

    if bsz == 0:
        return {
            "grid": grid,
            "f": torch.empty((0, m), dtype=torch.float64, device=device),
            "sigma": torch.empty((0, m), dtype=torch.float64, device=device),
            "lower": torch.empty((0, m), dtype=torch.float64, device=device),
            "upper": torch.empty((0, m), dtype=torch.float64, device=device),
            "noise_est": torch.empty((0,), dtype=torch.float64, device=device),
            "lam": torch.empty((0,), dtype=torch.float64, device=device),
            "sigma_w2": torch.empty((0,), dtype=torch.float64, device=device),
            "alpha": torch.empty((0, m - 2), dtype=torch.float64, device=device),
            "tension": torch.empty((0, m - 1), dtype=torch.float64, device=device),
            "min_before_clip": torch.empty((0,), dtype=torch.float64, device=device),
            "dof_eff": torch.empty((0,), dtype=torch.float64, device=device),
            "t_max": torch.empty((0,), dtype=torch.float64, device=device),
            "y_max": torch.empty((0,), dtype=torch.float64, device=device),
        }
    if n_max == 0:
        raise ValueError("Input sequence dimension N_max must be >= 1 for non-empty batches.")

    h = 1.0 / (m - 1)
    mask_b = mask.to(device=device, dtype=torch.bool)
    origin_b = origin_anchored.to(device=device, dtype=torch.bool)

    # Moving-frame normalization Phi (sanitizing padded entries before scaling).
    t_clean = t.to(device=device, dtype=torch.float64).masked_fill(~mask_b, 0.0)
    y_clean = y.to(device=device, dtype=torch.float64).masked_fill(~mask_b, 0.0)
    t_max = t_clean.amax(dim=1, keepdim=True).clamp_min(1e-12)
    y_max = y_clean.amax(dim=1, keepdim=True).clamp_min(1e-12)
    tau = (t_clean / t_max).clamp(0.0, 1.0)
    yn = (y_clean / y_max).clamp(0.0, 1.0)

    # Linear hat-basis interpolation matrix Psi [B, N_max, M] and observation precision.
    psi = _hat_basis_matrix_batch(tau, mask_b, m)
    w = mask_b.to(dtype=torch.float64)
    w[:, 0] = torch.where(
        origin_b & mask_b[:, 0],
        w.new_full((bsz,), _ORIGIN_WEIGHT),
        w[:, 0],
    )
    w_psi = psi * w.unsqueeze(-1)
    w_mat = torch.bmm(w_psi.transpose(1, 2), psi)
    rhs_col = torch.bmm(psi.transpose(1, 2), (w * yn).unsqueeze(-1))

    n_eff = mask_b.sum(dim=1).to(dtype=torch.float64)
    df = (n_eff - 2.0).clamp_min(1.0)

    # ------------------------------------------------------------------
    # Pass 1: Global stationary REML smoothing spline
    # ------------------------------------------------------------------
    lam1, f1_pass, _, f_pilot = _select_reml_batch(
        psi,
        w,
        yn,
        w_mat,
        rhs_col,
        q0,
        df,
        eye_m,
        return_chol=False,
        capture_pilot=True,
    )

    # ------------------------------------------------------------------
    # Pass 2: Spatially adaptive roughness (Yue et al. 2014) + REML
    # ------------------------------------------------------------------
    if f_pilot is None:
        f_ref = f1_pass
    else:
        f_ref = torch.where((lam1 <= _PILOT_LAM_CAP).unsqueeze(-1), f1_pass, f_pilot)

    c = (f_ref[:, :-2] - 2.0 * f_ref[:, 1:-1] + f_ref[:, 2:]).abs() / (h**2)
    c_sorted = torch.sort(c, dim=1).values
    c_med = _percentile_sorted(c_sorted, 0.5)
    c_q75 = _percentile_sorted(c_sorted, 0.75)
    c_scale = torch.maximum(c_med, c_q75 * 0.25).clamp_min(1e-3)

    alpha = torch.rsqrt(1.0 + (c / c_scale.unsqueeze(-1)) ** 2)
    geo_mean = torch.exp(torch.log(alpha.clamp_min(1e-12)).mean(dim=1, keepdim=True))
    alpha = alpha / geo_mean

    q_unit = _adaptive_q_unit_batch(alpha, h, idx0)
    lam_star, f_adapt, chol_adapt, _ = _select_reml_batch(
        psi,
        w,
        yn,
        w_mat,
        rhs_col,
        q_unit,
        df,
        eye_m,
        return_chol=True,
        capture_pilot=False,
    )
    assert chol_adapt is not None
    q_adapt = lam_star[:, None, None] * q_unit

    # Effective degrees of freedom and robust noise scale on measured dots.
    v_mat = torch.linalg.solve_triangular(chol_adapt, psi.transpose(1, 2), upper=False)
    s_diag = w * (v_mat * v_mat).sum(dim=1)
    meas_mask = mask_b.clone()
    meas_mask[:, 0] = mask_b[:, 0] & (~origin_b)
    meas_f = meas_mask.to(dtype=torch.float64)

    res_adapt = torch.bmm(psi, f_adapt.unsqueeze(-1)).squeeze(-1) - yn
    n_meas = meas_f.sum(dim=1)
    dof_meas = (meas_f * s_diag).sum(dim=1)
    dof_eff = s_diag.sum(dim=1)
    rss_meas = (meas_f * (res_adapt * res_adapt)).sum(dim=1)
    sigma_eps = torch.sqrt((rss_meas / (n_meas - dof_meas).clamp_min(1.0)).clamp_min(1e-10))

    # ------------------------------------------------------------------
    # Pass 3: Positivity & anti-ringing dimensionless local tension
    # ------------------------------------------------------------------
    ten = torch.zeros((bsz, m - 1), dtype=torch.float64, device=device)
    bar = torch.zeros((bsz, m), dtype=torch.float64, device=device)

    # Clamp flat zero/LOD intervals so Gibbs ringing never lifts or dips flat zero tails.
    if n_max >= 2:
        pair_valid = mask_b[:, :-1] & mask_b[:, 1:]
        zero_pair = pair_valid & (yn[:, :-1] == 0.0) & (yn[:, 1:] == 0.0)
        in_zero_interval = (
            zero_pair[:, :, None]
            & (mids[None, None, :] >= tau[:, :-1, None] - 1e-12)
            & (mids[None, None, :] <= tau[:, 1:, None] + 1e-12)
        )
        ten = ten.masked_fill(in_zero_interval.any(dim=1), _ZERO_TAIL_TENSION)

    base_pos = w_mat + q_adapt + _RIDGE * eye_m
    f = f_adapt.clone()
    active = torch.ones(bsz, dtype=torch.bool, device=device)

    for it in range(_MAX_TENSION_ITERS):
        if it == 0:
            # Curves with ten == 0 and bar == 0 already have exact solution f_adapt.
            need_solve = (ten > 0.0).any(dim=-1)
            idx = torch.nonzero(need_solve, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                sub_ten = ten.index_select(0, idx)
                sub_a = base_pos.index_select(0, idx) + _tension_matrix_batch(sub_ten, h, idx0)
                sub_chol = _safe_cholesky_batch(sub_a, eye_m)
                sub_f = torch.cholesky_solve(
                    rhs_col.index_select(0, idx), sub_chol, upper=False
                ).squeeze(-1)
                f.index_copy_(0, idx, sub_f)
            active = f.amin(dim=-1) < -1e-9
        else:
            idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                break
            sub_ten = ten.index_select(0, idx)
            sub_bar = bar.index_select(0, idx)
            sub_a = base_pos.index_select(0, idx) + _tension_matrix_batch(sub_ten, h, idx0)
            sub_a.diagonal(dim1=-2, dim2=-1).add_(sub_bar)
            sub_chol = _safe_cholesky_batch(sub_a, eye_m)
            sub_f = torch.cholesky_solve(
                rhs_col.index_select(0, idx), sub_chol, upper=False
            ).squeeze(-1)
            f.index_copy_(0, idx, sub_f)
            active.index_copy_(0, idx, sub_f.amin(dim=-1) < -1e-9)

        if not bool(active.any()):
            break

        neg = (f < 0.0) & active.unsqueeze(-1)
        touch = neg[:, :-1] | neg[:, 1:]
        ten_next = torch.where(ten == 0.0, ten.new_full((1,), 1.0), ten * 4.0)
        ten = torch.where(touch, ten_next, ten)
        bar = bar + neg.to(dtype=torch.float64) * (10.0 * (2.0**it))

    min_before_clip = f.amin(dim=-1)
    f = f.clamp_min(0.0)

    # ------------------------------------------------------------------
    # Bayesian posterior std with honest IBM gap variance
    # ------------------------------------------------------------------
    qf_final = torch.bmm(q_unit, f.unsqueeze(-1)).squeeze(-1)
    j_adapt = (f * qf_final).sum(dim=-1)
    sigma_eps2 = sigma_eps * sigma_eps
    # Continuous Wahba IBM prior scale: J(f) ~ sigma_w^2 * chi^2_{n - 2} (mesh-independent).
    sigma_w2 = torch.maximum(sigma_eps2 / lam_star, j_adapt / df).clamp_min(1e-4)
    inv_sig_e2 = 1.0 / sigma_eps2.clamp_min(1e-8)

    w_bayes = w.clone()
    origin_cap = torch.minimum(w_bayes[:, 0], 1e11 / inv_sig_e2)
    w_bayes[:, 0] = torch.where(origin_b & mask_b[:, 0], origin_cap, w_bayes[:, 0])
    w_mat_bayes = torch.bmm((psi * w_bayes.unsqueeze(-1)).transpose(1, 2), psi)

    t_mat_final = _tension_matrix_batch(ten, h, idx0)
    inv_sig_w2 = 1.0 / sigma_w2
    a_bayes = (
        inv_sig_e2[:, None, None] * w_mat_bayes
        + inv_sig_w2[:, None, None] * (q_unit + t_mat_final)
        + _RIDGE * eye_m
    )
    chol_b = _safe_cholesky_batch(a_bayes, eye_m)
    l_inv = torch.linalg.solve_triangular(chol_b, eye_m.expand(bsz, m, m), upper=False)
    sigma_post = torch.sqrt((l_inv * l_inv).sum(dim=-2).clamp_min(0.0))

    lower = (f - _CI_Z * sigma_post).clamp_min(0.0)
    upper = f + _CI_Z * sigma_post

    return {
        "grid": grid,
        "f": f,
        "sigma": sigma_post,
        "lower": lower,
        "upper": upper,
        "noise_est": sigma_eps,
        "lam": lam_star,
        "sigma_w2": sigma_w2,
        "alpha": alpha,
        "tension": ten,
        "min_before_clip": min_before_clip,
        "dof_eff": dof_eff,
        "t_max": t_max.squeeze(-1),
        "y_max": y_max.squeeze(-1),
    }


@torch.no_grad()
def build_object_batch(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    m: int = MESH_M,
) -> dict[str, torch.Tensor]:
    """Construct batched continuous non-negative Analog Objects and Uncertainty Valleys.

    Parameters
    ----------
    t:
        Timestamps tensor of shape ``[B, N_max]`` (padded positions arbitrary when ``~mask``).
    y:
        Non-negative observations tensor of shape ``[B, N_max]``.
    mask:
        Boolean validity mask of shape ``[B, N_max]`` (``True`` for valid effective dots).
    origin_anchored:
        Boolean tensor of shape ``[B]`` (``True`` iff dot 0 is the pinned ``(0, 0)`` anchor).
    m:
        Uniform mesh resolution on ``[0, 1]`` (default ``MESH_M = 128``).

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary of ``float32`` tensors on ``t.device`` containing ``grid``, ``f``,
        ``sigma``, ``lower``, ``upper``, ``noise_est``, ``lam``, ``sigma_w2``,
        ``alpha``, ``tension``, ``min_before_clip``, ``dof_eff``, ``t_max``, ``y_max``.
    """
    out_f64 = _build_object_batch_f64(t, y, mask, origin_anchored, m=m)
    return {k: v.to(dtype=torch.float32) for k, v in out_f64.items()}


def step_signature_d3_batch(dx: torch.Tensor) -> Signature3:
    """Exact depth-3 signature ``exp(dx)`` for step increments ``dx`` of shape ``(..., 3)``."""
    arr = dx.to(dtype=torch.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected dx with last dimension 3, got shape {tuple(arr.shape)}.")
    s1 = arr
    s2 = 0.5 * (arr[..., :, None] * arr[..., None, :])
    s3 = (1.0 / 6.0) * (
        arr[..., :, None, None] * arr[..., None, :, None] * arr[..., None, None, :]
    )
    return s1, s2, s3


def chen_combine_d3_batch(a: Signature3, b: Signature3) -> Signature3:
    """Exact Chen tensor product ``A (x) B`` truncated at depth 3 in ``T_3(R^3)``."""
    a1, a2, a3 = a
    b1, b2, b3 = b
    c1 = a1 + b1
    c2 = a2 + a1[..., :, None] * b1[..., None, :] + b2
    c3 = (
        a3
        + a2[..., :, :, None] * b1[..., None, None, :]
        + a1[..., :, None, None] * b2[..., None, :, :]
        + b3
    )
    return c1, c2, c3


def _reduce_signatures_d3_batch(
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
) -> Signature3:
    """Associative binary-tree Chen reduction over the step axis preceding grade dimensions."""
    k = s1.shape[-2]
    while k > 1:
        half = k // 2
        even_end = 2 * half
        even = (
            s1[..., :even_end:2, :],
            s2[..., :even_end:2, :, :],
            s3[..., :even_end:2, :, :, :],
        )
        odd = (
            s1[..., 1:even_end:2, :],
            s2[..., 1:even_end:2, :, :],
            s3[..., 1:even_end:2, :, :, :],
        )
        c1, c2, c3 = chen_combine_d3_batch(even, odd)
        if k % 2 == 1:
            s1 = torch.cat((c1, s1[..., -1:, :]), dim=-2)
            s2 = torch.cat((c2, s2[..., -1:, :, :]), dim=-3)
            s3 = torch.cat((c3, s3[..., -1:, :, :, :]), dim=-4)
        else:
            s1, s2, s3 = c1, c2, c3
        k = s1.shape[-2]
    return s1[..., 0, :], s2[..., 0, :, :], s3[..., 0, :, :, :]


def signature_to_logsig_d3_batch(
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
) -> torch.Tensor:
    """Project batched depth-3 signatures ``(s1, s2, s3)`` to exact 14D Lyndon log-signatures."""
    a1 = s1.to(dtype=torch.float64)
    a2 = s2.to(dtype=torch.float64)
    a3 = s3.to(dtype=torch.float64)

    l1 = a1
    a1_outer = a1[..., :, None] * a1[..., None, :]
    l2 = a2 - 0.5 * a1_outer
    l2_coords = torch.stack(
        (
            0.5 * (l2[..., 0, 1] - l2[..., 1, 0]),
            0.5 * (l2[..., 0, 2] - l2[..., 2, 0]),
            0.5 * (l2[..., 1, 2] - l2[..., 2, 1]),
        ),
        dim=-1,
    )

    s1_s2 = a1[..., :, None, None] * a2[..., None, :, :]
    s2_s1 = a2[..., :, :, None] * a1[..., None, None, :]
    s1_cubed = a1_outer[..., :, :, None] * a1[..., None, None, :]
    l3 = a3 - 0.5 * (s1_s2 + s2_s1) + (1.0 / 3.0) * s1_cubed

    l3_flat = l3.reshape(*a1.shape[:-1], 27)
    p_lyn_t = _get_p_lyn_t(a1.device)
    l3_coords = l3_flat @ p_lyn_t

    return torch.cat((l1, l2_coords, l3_coords), dim=-1)


def chunked_logsig_d3_batch(
    X: torch.Tensor,
    n_chunks: int = N_CHUNKS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact batched chunked and global depth-3 Lyndon log-signatures for ``X [B, M, 3]``.

    Parameters
    ----------
    X:
        Batch of 3-channel paths of shape ``[B, M, 3]`` (typically ``[grid, f*, sigma]``).
    n_chunks:
        Number of contiguous chunks partitioning the elementary path increments (default ``32``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(chunk_logsig [B, n_chunks, 14], global_logsig [B, 14])`` in ``float32`` on ``X.device``.
    """
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError(f"Expected path batch X of shape [B, M, 3], got {tuple(X.shape)}.")
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}.")

    bsz, t_len, _ = X.shape
    device = X.device
    if bsz == 0 or t_len <= 1:
        return (
            torch.zeros((bsz, n_chunks, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
            torch.zeros((bsz, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
        )

    pts = X.to(dtype=torch.float64)
    dx = pts[:, 1:, :] - pts[:, :-1, :]  # [B, T - 1, 3]

    plan = _get_chunk_plan(t_len, n_chunks, device)
    if plan.max_steps == 0:
        return (
            torch.zeros((bsz, n_chunks, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
            torch.zeros((bsz, LOGSIG_DIM_D3), dtype=torch.float32, device=device),
        )

    # Gather elementary increments per chunk and zero-pad shorter chunks with the Chen identity.
    chunk_dx = dx[:, plan.step_idx_safe, :] * plan.step_valid[None, :, :, None]
    s1, s2, s3 = step_signature_d3_batch(chunk_dx)
    c_s1, c_s2, c_s3 = _reduce_signatures_d3_batch(s1, s2, s3)

    chunk_logsig = signature_to_logsig_d3_batch(c_s1, c_s2, c_s3)
    g1, g2, g3 = _reduce_signatures_d3_batch(c_s1, c_s2, c_s3)
    global_logsig = signature_to_logsig_d3_batch(g1, g2, g3)

    return chunk_logsig.to(dtype=torch.float32), global_logsig.to(dtype=torch.float32)


@torch.no_grad()
def featurize_batch(
    t: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    origin_anchored: torch.Tensor,
    *,
    m: int = MESH_M,
    n_chunks: int = N_CHUNKS,
) -> dict[str, torch.Tensor]:
    """End-to-end batched Analog Object construction and depth-3 log-signature featurization.

    Parameters
    ----------
    t:
        Timestamps tensor of shape ``[B, N_max]``.
    y:
        Non-negative observations tensor of shape ``[B, N_max]``.
    mask:
        Boolean validity mask of shape ``[B, N_max]``.
    origin_anchored:
        Boolean tensor of shape ``[B]`` indicating whether dot 0 is the pinned ``(0, 0)`` anchor.
    m:
        Uniform mesh resolution on ``[0, 1]`` (default ``128``).
    n_chunks:
        Number of contiguous log-signature chunks (default ``32``).

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary of ``float32`` tensors on ``t.device``:
        ``f [B, M]``, ``sigma [B, M]``, ``lower [B, M]``, ``upper [B, M]``,
        ``noise_est [B]``, ``chunk_logsig [B, n_chunks, 14]``,
        ``global_logsig [B, 14]``, and ``boundary_feats [B, 4]``
        (``[origin_anchored, f[:, 0], f[:, -1], noise_est]``).
    """
    obj = _build_object_batch_f64(t, y, mask, origin_anchored, m=m)
    bsz = obj["f"].shape[0]
    grid_b = obj["grid"].unsqueeze(0).expand(bsz, m)
    path_f64 = torch.stack((grid_b, obj["f"], obj["sigma"]), dim=-1)
    chunk_logsig, global_logsig = chunked_logsig_d3_batch(path_f64, n_chunks=n_chunks)

    f_f32 = obj["f"].to(dtype=torch.float32)
    sigma_f32 = obj["sigma"].to(dtype=torch.float32)
    lower_f32 = obj["lower"].to(dtype=torch.float32)
    upper_f32 = obj["upper"].to(dtype=torch.float32)
    noise_est_f32 = obj["noise_est"].to(dtype=torch.float32)
    origin_f32 = origin_anchored.to(device=t.device, dtype=torch.float32)
    boundary_feats = torch.stack(
        (origin_f32, f_f32[:, 0], f_f32[:, -1], noise_est_f32),
        dim=-1,
    )

    return {
        "f": f_f32,
        "sigma": sigma_f32,
        "lower": lower_f32,
        "upper": upper_f32,
        "noise_est": noise_est_f32,
        "chunk_logsig": chunk_logsig,
        "global_logsig": global_logsig,
        "boundary_feats": boundary_feats,
    }
