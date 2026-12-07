"""Is a feature real? A GPU global-envelope test of the ruler strip against observation noise.

The hot strip (``Ride.hot_segments``) marks stretches where a straight ruler fails to fit the
curve (0th-derivative orthogonal Total-Least-Squares deviation). On noisy sparse dots a curve
can still bend slightly by chance; this module asks whether each candidate feature segment beats
what observation noise around a straight line could produce:

* Null hypothesis: nothing nonlinear is happening — the curve is the least-squares straight line
  through the observations, sampled with the app's own noise estimate (``Curve.noise``, Gaussian,
  with the observed timestamps and replicate pattern) ``n_sim`` times in the data's own frame
  (same height scale and Talbot banking).
* Same linear operator on data and nulls: when ``denoise`` is active, ``whittaker_smoother``
  produces a linear matrix ``S`` depending only on ``(tau, sigma, replicate_counts)`` that
  reproduces every straight line identically (``S @ (a + b * tau) == a + b * tau``). Applying
  ``S`` to row 0 (observed) and rows 1..n_sim (nulls) preserves exact finite-sample
  exchangeability under the null while averaging down noise as ``1 / sqrt(n)`` when more dots
  are available.
* Statistic: studentized multiscale 0th-derivative orthogonal TLS ruler deviation across spans
  ``(L/6, L/3, 2L/3, L)``, studentized symmetrically by the pooled RMS across all ``n_sim + 1``
  rows (permutation-equivariant, Myllymaki et al. 2017, JRSS-B 79:381).
* Test: the one-sided ('greater') global extreme-rank-length (ERL) envelope, Myllymaki &
  Mrkvicka, "GET: Global envelopes in R", arXiv:1911.06583, appendix A.1-A.2, eqs. 7-10.
  Implemented in pure batched PyTorch (``erl_envelope_torch``) matching SciPy mid-ranks and
  lexical rank ordering to machine precision without CPU round-trips. A candidate segment
  ``[a, b]`` of ``Ride.hot_segments`` survives intact at level ``alpha`` iff the curve leaves
  the ``100(1 - alpha)%`` global upper envelope somewhere inside ``[a, b]``.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata

from retrofit.curve.pen import whittaker_smoother
from retrofit.curve.ride import Ride
from retrofit.types import FloatArray, TraceData

_DTYPE = torch.float64
_EPS = float(np.finfo(np.float64).eps)
_RULER_TEST_BINS = 192


def default_device() -> torch.device:
    """The GPU when there is one, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- batched path pipeline


def _talbot_batched(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``geometry.talbot_aspect`` for a batch of heights y (B, n) over shared times x (n,).

    Same objective, same convex derivative in b = log a, same bracket from the Manhattan
    solution; fixed-iteration safeguarded bisection avoids GPU-CPU sync stalls inside loops.
    """
    dx = (x[1:] - x[:-1]).abs()
    dy = (y[:, 1:] - y[:, :-1]).abs()
    sx = float(dx.sum().item())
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
    lo_b, hi_b = b0 - 4.0, b0 + 4.0
    while bool((ok & (slope(lo_b) > 0.0)).any()):
        lo_b = torch.where(ok & (slope(lo_b) > 0.0), lo_b - 4.0, lo_b)
    while bool((ok & (slope(hi_b) < 0.0)).any()):
        hi_b = torch.where(ok & (slope(hi_b) < 0.0), hi_b + 4.0, hi_b)
    # 60 bisection steps shrink width 8.0 by 2^-60 < 1e-17 (< float64 eps) with zero sync stalls.
    for _ in range(60):
        mid = 0.5 * (lo_b + hi_b)
        above = slope(mid) > 0.0
        hi_b = torch.where(above, mid, hi_b)
        lo_b = torch.where(above, lo_b, mid)
    return torch.where(ok, torch.exp(0.5 * (lo_b + hi_b)), torch.ones_like(sy))


def _deboor(t: torch.Tensor, c: torch.Tensor, k: int, q: torch.Tensor) -> torch.Tensor:
    """Value of the B-splines (knots t (B, L), coefficients c (B, n), degree k) at q (B, M)."""
    t_c = t.contiguous()
    q_c = q.contiguous()
    n = c.shape[1]
    if k == 0:
        span = (torch.searchsorted(t_c, q_c, right=True) - 1).clamp(0, n - 1)
        return c.gather(1, span)
    span = (torch.searchsorted(t_c, q_c, right=True) - 1).clamp(k, n - 1)
    d = [c.gather(1, span - k + j) for j in range(k + 1)]
    for r in range(1, k + 1):
        for j in range(k, r - 1, -1):
            left = t_c.gather(1, span - k + j)
            right = t_c.gather(1, span + 1 + j - r)
            denom = right - left
            safe = torch.where(denom > 0.0, denom, torch.ones_like(denom))
            alpha = torch.where(denom > 0.0, (q_c - left) / safe, torch.zeros_like(q_c))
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
    """|bend| (banked frame) of the app's B-spline path at the times ``tau_eval``."""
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

    t1, c1 = _derivative(knots, cx, k)
    target = torch.as_tensor(np.asarray(tau_eval, dtype=np.float64), dtype=_DTYPE, device=dev)
    target = target[None, :].expand(rows, -1).contiguous()
    greville = torch.stack(
        [knots[:, i + 1 : i + k + 1].mean(dim=1) for i in range(n)], dim=1
    ).contiguous()
    j = (torch.searchsorted(cx, target, right=True) - 1).clamp(0, n - 2)
    c0, c1_ = cx.gather(1, j), cx.gather(1, j + 1)
    g0, g1 = greville.gather(1, j), greville.gather(1, j + 1)
    q = (g0 + (target - c0) / (c1_ - c0) * (g1 - g0)).clamp(0.0, 1.0)
    lo, hi = torch.zeros_like(q), torch.ones_like(q)
    last = torch.full_like(q, torch.inf)
    tol = 4.0 * _EPS
    # 24 unrolled safeguarded Newton-bisection steps reach machine precision without GPU syncs.
    for _ in range(24):
        f = _deboor(knots, cx, k, q) - target
        lo = torch.where(f < 0.0, q, lo)
        hi = torch.where(f > 0.0, q, hi)
        mid = 0.5 * (lo + hi)
        newton = q - f / _deboor(t1, c1, k - 1, q)
        done = (f == 0.0) | (mid <= lo) | (mid >= hi) | ((newton - q).abs() <= tol)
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


# ---------------------------------------------------------------- batched 0th-derivative ruler


def _batched_multiscale_ruler(
    bx_ctrl: torch.Tensor,
    by_ctrl: torch.Tensor,
    *,
    degree: int,
    n_groups: int,
    rows_per_group: int,
    m_bins: int = _RULER_TEST_BINS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute studentized multiscale orthogonal TLS ruler stats on GPU for ``G`` curve groups.

    ``bx_ctrl`` and ``by_ctrl`` have shape ``(G * S, n_ctrl)`` where ``S = rows_per_group``
    (row 0 is observed data, rows 1..S-1 are null simulations in that curve's banked frame).
    Returns ``(F_stat, s_prop)`` with ``F_stat`` of shape ``(G, S, m_bins)`` and normalized
    arc-length midpoints ``s_prop`` of shape ``(m_bins,)`` in ``(0, 1)``.
    """
    dev = bx_ctrl.device
    total_rows, n_ctrl = bx_ctrl.shape
    k = max(1, min(int(degree), n_ctrl - 1))
    knots = _schoenberg_knots(bx_ctrl, by_ctrl, k)

    n_fine = 2 * m_bins
    qf = torch.linspace(0.0, 1.0, n_fine + 1, dtype=_DTYPE, device=dev)[None, :].expand(
        total_rows, n_fine + 1
    )
    xf = _deboor(knots, bx_ctrl, k, qf)
    yf = _deboor(knots, by_ctrl, k, qf)

    ds_f = torch.hypot(xf[:, 1:] - xf[:, :-1], yf[:, 1:] - yf[:, :-1])
    sf = torch.cat(
        [torch.zeros((total_rows, 1), dtype=_DTYPE, device=dev), torch.cumsum(ds_f, dim=1)], dim=1
    ).contiguous()
    total_len = sf[:, -1:].clamp_min(1e-12)

    # Vectorized arc-length resampling across all G * S rows simultaneously on GPU.
    sg = (
        torch.linspace(0.0, 1.0, m_bins + 1, dtype=_DTYPE, device=dev)[None, :] * total_len
    ).contiguous()
    idx_seg = (torch.searchsorted(sf, sg, right=True) - 1).clamp(0, n_fine - 1)
    s0 = sf.gather(1, idx_seg)
    s1 = sf.gather(1, idx_seg + 1)
    x0 = xf.gather(1, idx_seg)
    x1 = xf.gather(1, idx_seg + 1)
    y0 = yf.gather(1, idx_seg)
    y1 = yf.gather(1, idx_seg + 1)
    d_seg = s1 - s0
    w_interp = torch.where(
        d_seg > 0.0, (sg - s0) / torch.where(d_seg > 0.0, d_seg, torch.ones_like(d_seg)), 0.0
    ).clamp(0.0, 1.0)
    xg = x0 + w_interp * (x1 - x0)
    yg = y0 + w_interp * (y1 - y0)

    h = (total_len[:, 0] / m_bins)[:, None]  # (G*S, 1)
    xm = 0.5 * (xg[:, :-1] + xg[:, 1:]) - xg[:, :1]
    ym = 0.5 * (yg[:, :-1] + yg[:, 1:]) - yg[:, :1]
    zero_col = torch.zeros((total_rows, 1), dtype=_DTYPE, device=dev)
    eps_tol = 64.0 * _EPS

    def _csum(arr: torch.Tensor) -> torch.Tensor:
        return torch.cat([zero_col, torch.cumsum(arr * h, dim=1)], dim=1)

    cx, cy = _csum(xm), _csum(ym)
    cxx, cyy, cxy = _csum(xm * xm), _csum(ym * ym), _csum(xm * ym)

    def _tls_span(i0: torch.Tensor, i1: torch.Tensor) -> torch.Tensor:
        span = ((i1 - i0).to(_DTYPE)[None, :] * h).clamp_min(1e-12)
        mx = (cx[:, i1] - cx[:, i0]) / span
        my = (cy[:, i1] - cy[:, i0]) / span
        sxx = ((cxx[:, i1] - cxx[:, i0]) / span - mx * mx).clamp_min(0.0)
        syy = ((cyy[:, i1] - cyy[:, i0]) / span - my * my).clamp_min(0.0)
        sxy = (cxy[:, i1] - cxy[:, i0]) / span - mx * my
        trace_cov = sxx + syy
        lam_min = 0.5 * (trace_cov - torch.hypot(sxx - syy, 2.0 * sxy))
        lam_min = torch.where(
            lam_min > eps_tol * (trace_cov + mx * mx + my * my),
            lam_min,
            torch.zeros_like(lam_min),
        )
        return torch.sqrt(lam_min)

    idx_m = torch.arange(m_bins, device=dev)
    scales = (
        max(6, m_bins // 6),
        max(12, m_bins // 3),
        max(24, (2 * m_bins) // 3),
        m_bins,
    )
    f_max = torch.zeros((n_groups, rows_per_group, m_bins), dtype=_DTYPE, device=dev)
    for w in scales:
        if w == m_bins:
            eb = _tls_span(
                torch.zeros(1, dtype=torch.int64, device=dev),
                torch.full((1,), m_bins, dtype=torch.int64, device=dev),
            ).expand(total_rows, m_bins)
        else:
            lo = (idx_m - w // 2).clamp(0, m_bins - w)
            eb = _tls_span(lo, lo + w)
        eb_g = eb.view(n_groups, rows_per_group, m_bins)
        # Pooled RMS across all S rows (0..S-1) is permutation-invariant, preserving exact H0
        # exchangeability in finite samples (Myllymaki et al. 2017, JRSS-B 79:381, sec. 2.2).
        rms = torch.sqrt((eb_g * eb_g).mean(dim=1, keepdim=True)).clamp_min(1e-15)
        f_max = torch.maximum(f_max, eb_g / rms)

    s_prop = (torch.arange(m_bins, dtype=_DTYPE, device=dev) + 0.5) / m_bins
    return f_max, s_prop


# ---------------------------------------------------------------- null model


def _fit_null_line(trace: TraceData) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(line_at_tau, finite_mask, counts)`` for the least-squares straight-line null."""
    u_obs = np.atleast_2d(np.asarray(trace.y_raw, dtype=np.float64).T).T / trace.scale.y_scale
    finite = np.isfinite(u_obs)
    tau_arr = np.asarray(trace.tau, dtype=np.float64)
    tau_rep = np.broadcast_to(tau_arr[:, None], u_obs.shape)
    slope, intercept = np.polyfit(tau_rep[finite], u_obs[finite], 1)
    line = intercept + slope * tau_arr
    counts = np.maximum(1.0, np.sum(finite, axis=1).astype(np.float64))
    return line, finite, counts


def null_heights(
    trace: TraceData,
    sigma: float,
    n_sim: int,
    *,
    seed: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Mean heights (n_sim, n) of data simulated from the straight-line null, data frame."""
    dev = device if device is not None else default_device()
    line, finite, counts = _fit_null_line(trace)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    mask = torch.as_tensor(finite, device=dev)
    noise = torch.randn((n_sim, *finite.shape), generator=gen, dtype=_DTYPE, device=dev)
    sim = torch.as_tensor(line, dtype=_DTYPE, device=dev)[None, :, None] + sigma * noise
    cnt_t = torch.as_tensor(counts, dtype=_DTYPE, device=dev)
    return torch.where(mask[None], sim, 0.0).sum(dim=2) / cnt_t[None, :]


# ---------------------------------------------------------------- ERL envelope


@dataclass(frozen=True, slots=True)
class Envelope:
    """One-sided ('greater') global ERL envelope; row 0 of the functions is the data."""

    measure: FloatArray  # ERL measure E_i of every function (small = extreme)
    p_value: float
    upper: dict[float, FloatArray]  # alpha -> upper envelope over the d points


def erl_envelope_torch(
    functions: torch.Tensor, alphas: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor, dict[float, torch.Tensor]]:
    """Batched GPU/Torch global ERL envelope of GET appendix A.2 (eqs. 7, 9, 10).

    Accepts ``functions`` of shape ``(G, S, D)`` (or ``(S, D)``, treated as ``G = 1``) and
    returns ``(measure (G, S), p_value (G,), upper {alpha: (G, D)})``, matching ``erl_envelope``
    with exact mid-ranks and lexical rank ordering.
    """
    t = functions[None, :, :] if functions.ndim == 2 else functions
    g_cnt, s_cnt, d_cnt = t.shape
    dev = t.device

    sorted_vals, order = torch.sort(t, dim=1, stable=True)
    is_new = torch.ones((g_cnt, s_cnt, d_cnt), dtype=torch.bool, device=dev)
    is_new[:, 1:, :] = sorted_vals[:, 1:, :] != sorted_vals[:, :-1, :]
    idx_s = torch.arange(s_cnt, device=dev)[None, :, None].expand(g_cnt, s_cnt, d_cnt)
    grp_start = torch.cummax(torch.where(is_new, idx_s, torch.zeros_like(idx_s)), dim=1)[0]

    is_end = torch.ones((g_cnt, s_cnt, d_cnt), dtype=torch.bool, device=dev)
    is_end[:, :-1, :] = is_new[:, 1:, :]
    grp_end = torch.flip(
        torch.cummin(
            torch.flip(
                torch.where(is_end, idx_s, torch.full_like(idx_s, s_cnt - 1)),
                dims=[1],
            ),
            dim=1,
        )[0],
        dims=[1],
    )
    mid_rank_sorted = 1.0 + 0.5 * (grp_start.to(_DTYPE) + grp_end.to(_DTYPE))
    ranks_asc = torch.empty_like(mid_rank_sorted)
    ranks_asc.scatter_(1, order, mid_rank_sorted)
    r_ik = (s_cnt + 1.0) - ranks_asc
    ordered, _ = torch.sort(r_ik, dim=2)

    q_int = torch.round(2.0 * ordered).to(torch.int64)
    base = int(2 * s_cnt + 2)
    step = 3 if (base**3) * (s_cnt + 1) < (1 << 62) else 1
    perm = torch.arange(s_cnt, device=dev)[None, :].expand(g_cnt, s_cnt).clone()
    grp = torch.zeros((g_cnt, s_cnt), dtype=torch.int64, device=dev)

    for c0 in range(0, d_cnt, step):
        c1 = min(d_cnt, c0 + step)
        mult = base ** (c1 - c0)
        key = grp * mult
        for j in range(c0, c1):
            col = q_int[:, :, j].gather(1, perm)
            key = key + col * (base ** (c1 - 1 - j))
        sub_ord = torch.argsort(key, dim=1, stable=True)
        perm = perm.gather(1, sub_ord)
        sorted_key = key.gather(1, sub_ord)
        new_g = torch.ones((g_cnt, s_cnt), dtype=torch.bool, device=dev)
        new_g[:, 1:] = sorted_key[:, 1:] != sorted_key[:, :-1]
        grp = torch.cumsum(new_g.to(torch.int64), dim=1) - 1
        # Check once after 9 columns and 27 columns to exit early without per-step sync overhead.
        if c0 in (6, 24) and bool((grp[:, -1] == s_cnt - 1).all()):
            break

    new_group = torch.ones((g_cnt, s_cnt), dtype=torch.bool, device=dev)
    new_group[:, 1:] = grp[:, 1:] != grp[:, :-1]
    pos = torch.arange(s_cnt, device=dev)[None, :].expand(g_cnt, s_cnt)
    group_start = torch.cummax(torch.where(new_group, pos, torch.zeros_like(pos)), dim=1)[0]
    before = torch.empty((g_cnt, s_cnt), dtype=_DTYPE, device=dev)
    before.scatter_(1, perm, group_start.to(_DTYPE))
    measure = before / s_cnt
    p_value = (measure <= measure[:, :1]).to(_DTYPE).sum(dim=1) / s_cnt

    meas_sorted = group_start.to(_DTYPE) / s_cnt
    upper: dict[float, torch.Tensor] = {}
    neg_inf = torch.full_like(t, -torch.inf)
    for alpha in alphas:
        allow_sorted = group_start <= alpha * s_cnt
        cut = torch.where(
            allow_sorted, meas_sorted, torch.full_like(meas_sorted, -1.0)
        ).max(dim=1, keepdim=True)[0]
        keep_mask = (measure >= cut)[:, :, None]
        upper[float(alpha)] = torch.where(keep_mask, t, neg_inf).max(dim=1)[0]

    return measure, p_value, upper


def erl_envelope(functions: FloatArray, alphas: tuple[float, ...]) -> Envelope:
    """Global ERL envelope of GET appendix A.2 (eqs. 7, 9, 10), alternative 'greater'."""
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


# ---------------------------------------------------------------- feature significance test


@dataclass(frozen=True, slots=True)
class CornerTest:
    """Ruler features of one ride that beat the global noise envelope, per level alpha."""

    alphas: tuple[float, ...]
    n_sim: int
    sigma: float
    p_value: float
    bend: FloatArray  # observed studentized multiscale ruler statistic along normalized s
    upper: dict[float, FloatArray]
    segments: dict[float, tuple[tuple[float, float], ...]]  # distance intervals
    windows: dict[float, tuple[tuple[float, float], ...]]  # normalized time intervals
    # Per raw hot segment: the smallest per-point null rank inside it, i.e. the smallest alpha
    # at which it could survive. A continuous strength, not corrected for multiplicity.
    strength: tuple[float, ...]


def _segment_strength(
    ride: Ride, s_prop: FloatArray, rank_share: FloatArray
) -> tuple[float, ...]:
    """Smallest per-point null rank inside each raw hot segment (small = strong)."""
    total_len = max(float(ride.distance[-1]), 1e-12)
    s_bins = s_prop * total_len
    out: list[float] = []
    for a, b in ride.hot_segments():
        inside = (s_bins >= a) & (s_bins <= b)
        out.append(float(rank_share[inside].min()) if np.any(inside) else 1.0)
    return tuple(out)


def _surviving_segments(
    ride: Ride,
    s_prop: FloatArray,
    observed: FloatArray,
    upper: dict[float, FloatArray],
) -> tuple[
    dict[float, tuple[tuple[float, float], ...]],
    dict[float, tuple[tuple[float, float], ...]],
]:
    """Keep each hot segment ``[a, b]`` intact where ``observed > upper[alpha]`` inside ``[a, b]``."""
    total_len = max(float(ride.distance[-1]), 1e-12)
    s_bins = s_prop * total_len
    hot_segs = ride.hot_segments()
    segments: dict[float, tuple[tuple[float, float], ...]] = {}
    windows: dict[float, tuple[tuple[float, float], ...]] = {}

    for alpha, env_u in upper.items():
        beat = observed > env_u
        kept: list[tuple[float, float]] = []
        for a, b in hot_segs:
            inside = (s_bins >= a) & (s_bins <= b)
            if np.any(inside):
                hit = bool(np.any(beat[inside]))
            else:
                nearest = int(np.argmin(np.abs(s_bins - 0.5 * (a + b))))
                hit = bool(beat[nearest])
            if hit:
                kept.append((a, b))
        segs_t = tuple(kept)
        segments[alpha] = segs_t
        windows[alpha] = tuple(
            (
                float(np.interp(a, ride.distance, ride.time)),
                float(np.interp(b, ride.distance, ride.time)),
            )
            for a, b in segs_t
        )
    return segments, windows


def corner_test_many(
    items: list[dict[str, Any]],
    *,
    alphas: tuple[float, ...],
    n_sim: int,
    device: torch.device | None = None,
    batch_size: int = 32,
) -> list[CornerTest]:
    """Batched GPU significance test for many curves at once.

    Each item in ``items`` is a dict with keys ``trace``, ``ride``, ``sigma``, ``degree``,
    ``refine``, ``seed``, and optional ``denoise`` (default ``True``) and ``banking``.
    Grouping by observation count ``n`` lets ``batch_size`` curves x ``(n_sim + 1)`` rows run
    in a single vectorized PyTorch pass on GPU.
    """
    if not items:
        return []
    dev = device if device is not None else default_device()
    alphas_t = tuple(float(a) for a in alphas)
    results: list[CornerTest | None] = [None] * len(items)

    # Group indices by (n_obs, degree, refine) so tensors stack cleanly without ragged padding.
    groups: dict[tuple[int, int, int], list[int]] = {}
    for idx, it in enumerate(items):
        n_obs = int(np.asarray(it["trace"].tau).size)
        key = (n_obs, int(it["degree"]), int(it["refine"]))
        groups.setdefault(key, []).append(idx)

    s_rows = int(n_sim) + 1
    for (n_obs, degree, refine), indices in groups.items():
        for start in range(0, len(indices), batch_size):
            chunk_idx = indices[start : start + batch_size]
            g_cnt = len(chunk_idx)

            tau_np = np.empty((g_cnt, n_obs), dtype=np.float64)
            s_mats_np = np.empty((g_cnt, n_obs, n_obs), dtype=np.float64)
            bankings = np.empty(g_cnt, dtype=np.float64)
            all_raw = torch.empty((g_cnt, s_rows, n_obs), dtype=_DTYPE, device=dev)

            for loc, orig_i in enumerate(chunk_idx):
                it = items[orig_i]
                tr: TraceData = it["trace"]
                sig = float(it["sigma"])
                denoise = bool(it.get("denoise", True))
                tau_arr = np.asarray(tr.tau, dtype=np.float64)
                u_arr = np.asarray(tr.u_mean, dtype=np.float64)
                tau_np[loc] = tau_arr

                line, finite, counts = _fit_null_line(tr)
                if denoise:
                    u_ctrl, s_mat = whittaker_smoother(tau_arr, u_arr, sig, counts=counts)
                else:
                    u_ctrl = u_arr
                    s_mat = np.eye(n_obs, dtype=np.float64)
                s_mats_np[loc] = s_mat

                if it.get("banking") is not None:
                    bankings[loc] = float(it["banking"])
                else:
                    from retrofit.curve.geometry import talbot_aspect

                    bankings[loc] = talbot_aspect(tau_arr, u_ctrl)

                gen = torch.Generator(device=dev)
                gen.manual_seed(int(it.get("seed", 0)))
                mask = torch.as_tensor(finite, device=dev)
                noise = torch.randn((n_sim, *finite.shape), generator=gen, dtype=_DTYPE, device=dev)
                sim = torch.as_tensor(line, dtype=_DTYPE, device=dev)[None, :, None] + sig * noise
                cnt_t = torch.as_tensor(counts, dtype=_DTYPE, device=dev)
                null_mean = torch.where(mask[None], sim, 0.0).sum(dim=2) / cnt_t[None, :]

                all_raw[loc, 0] = torch.as_tensor(u_arr, dtype=_DTYPE, device=dev)
                all_raw[loc, 1:] = null_mean

            s_mats_t = torch.as_tensor(s_mats_np, dtype=_DTYPE, device=dev)
            heights_smooth = torch.bmm(all_raw, s_mats_t.transpose(1, 2))
            heights_smooth[:, 0, :] = heights_smooth[:, 0, :].clamp_min(0.0)

            bank_t = torch.as_tensor(bankings, dtype=_DTYPE, device=dev)
            kx = torch.rsqrt(bank_t)[:, None, None]
            ky = torch.sqrt(bank_t)[:, None, None]

            x_t = torch.as_tensor(tau_np, dtype=_DTYPE, device=dev)[:, None, :].expand(
                g_cnt, s_rows, n_obs
            )
            y_t = heights_smooth

            for _ in range(max(0, refine)):
                n_cur = x_t.shape[2]
                x_new = torch.empty((g_cnt, s_rows, 2 * n_cur - 1), dtype=_DTYPE, device=dev)
                x_new[:, :, 0::2] = x_t
                x_new[:, :, 1::2] = 0.5 * (x_t[:, :, :-1] + x_t[:, :, 1:])
                y_new = torch.empty((g_cnt, s_rows, 2 * n_cur - 1), dtype=_DTYPE, device=dev)
                y_new[:, :, 0::2] = y_t
                y_new[:, :, 1::2] = 0.5 * (y_t[:, :, :-1] + y_t[:, :, 1:])
                x_t, y_t = x_new, y_new

            n_ctrl = x_t.shape[2]
            bx_flat = (x_t * kx).reshape(g_cnt * s_rows, n_ctrl).contiguous()
            by_flat = (y_t * ky).reshape(g_cnt * s_rows, n_ctrl).contiguous()

            f_stat, s_prop_t = _batched_multiscale_ruler(
                bx_flat,
                by_flat,
                degree=degree,
                n_groups=g_cnt,
                rows_per_group=s_rows,
            )
            _, p_vals_t, upper_t = erl_envelope_torch(f_stat, alphas_t)

            f_obs_np = f_stat[:, 0, :].cpu().numpy()
            p_vals_np = p_vals_t.cpu().numpy()
            upper_np = {a: u.cpu().numpy() for a, u in upper_t.items()}
            s_prop_np = s_prop_t.cpu().numpy()
            # Per-point null rank: share of null rows at least as large as the data at s.
            rank_np = (
                ((f_stat[:, 1:, :] >= f_stat[:, :1, :]).sum(dim=1).to(_DTYPE) + 1.0) / s_rows
            ).cpu().numpy()

            for loc, orig_i in enumerate(chunk_idx):
                it = items[orig_i]
                ride_i: Ride = it["ride"]
                obs_i = f_obs_np[loc]
                up_i = {a: upper_np[a][loc] for a in alphas_t}
                segs_i, wins_i = _surviving_segments(ride_i, s_prop_np, obs_i, up_i)
                results[orig_i] = CornerTest(
                    alphas=alphas_t,
                    n_sim=int(n_sim),
                    sigma=float(it["sigma"]),
                    p_value=float(p_vals_np[loc]),
                    bend=obs_i,
                    upper=up_i,
                    segments=segs_i,
                    windows=wins_i,
                    strength=_segment_strength(ride_i, s_prop_np, rank_np[loc]),
                )

    return [r for r in results if r is not None]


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
    denoise: bool = True,
    banking: float | None = None,
    device: torch.device | None = None,
) -> CornerTest:
    """Which of the ride's ruler features beat the straight-line noise envelope, per alpha."""
    return corner_test_many(
        [
            {
                "trace": trace,
                "ride": ride,
                "sigma": sigma,
                "degree": degree,
                "refine": refine,
                "seed": seed,
                "denoise": denoise,
                "banking": banking,
            }
        ],
        alphas=alphas,
        n_sim=n_sim,
        device=device,
        batch_size=1,
    )[0]


def corner_test_curve(curve: Any, **kwargs: Any) -> CornerTest:
    """``corner_test`` for a built Curve (B-spline pen with a ride), with its own noise."""
    if curve.ride is None:
        raise ValueError("the curve has no ride (B-spline pen of degree >= 3 needed)")
    return corner_test(
        curve.trace,
        curve.ride,
        curve.noise,
        degree=curve.config.bspline_degree,
        refine=curve.config.bspline_refine,
        denoise=curve.config.denoise,
        banking=curve.banking,
        **kwargs,
    )


__all__ = [
    "CornerTest",
    "Envelope",
    "batched_bends",
    "corner_test",
    "corner_test_curve",
    "corner_test_many",
    "default_device",
    "erl_envelope",
    "erl_envelope_torch",
    "null_heights",
]
