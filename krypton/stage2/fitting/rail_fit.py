"""Stage II, spline only (Edy 12-15: "i'm not supposed to GUESS i'm supposed to look at the spline and say what that
spline component IS").

After the rail is built the dots are never read again. Every tree is fit to the rail itself: least squares of
tree(t) - rail(t) on a dense grid over the whole box (VarPro: linear weights solved exactly, the tree's inner
numbers by multistart + least_squares). Nothing here takes rail.t_dots or rail.y_dots.

Rate bound: on a grid of spacing h a rate |a| is only visible if exp(-|a| h) is above float eps, so
|a| <= ln(1/eps) / h. Past that every value draws the same curve on the grid.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from krypton.grammar.ast import Exp, Node, Periodic
from krypton.grammar.eval_ast import collect_param_specs, eval_basis_columns, honest_param_count, solve_varpro
from krypton.grammar.sampler import draw_param
from krypton.stage1.preprocess.rail import Rail
from krypton.stage2.fitting.fitter import FitResult, _fft_dominant_modes

N_GRID = 512
_LN_INV_EPS = float(-np.log(np.finfo(np.float64).eps))


def grid() -> np.ndarray:
    return np.linspace(0.0, 1.0, N_GRID)


def _result(ast: Node, th: np.ndarray, rail: Rail, td: np.ndarray) -> FitResult:
    y_rail = rail.spline(td)
    with np.errstate(all="ignore"):
        phi, sat = eval_basis_columns(ast, th, td, t_dense=td)
        coefs, yh = solve_varpro(phi, y_rail)
    # dot fields kept only so old reports still load; the rail pipeline never reads them
    with np.errstate(all="ignore"):
        phi_d, _ = eval_basis_columns(ast, th, rail.t_dots, t_dense=td)
    yd = phi_d @ coefs
    return FitResult(ast=ast, theta=th, coefs=coefs, y_dots_hat=yd, y_rail_hat=yh, t_dense=td,
                     dot_rmse=float("nan"), rail_rmse=float(np.sqrt(np.mean((yh - y_rail) ** 2))),
                     k_honest=honest_param_count(ast, th, t_dense=td), saturated=bool(sat))


def rail_residual_fn(ast: Node, td: np.ndarray, y_rail: np.ndarray):
    def res(th):
        with np.errstate(all="ignore"):
            phi, _ = eval_basis_columns(ast, th, td, t_dense=td)
            if not np.all(np.isfinite(phi)):
                return np.full(len(td), 1e3)
            _, yh = solve_varpro(phi, y_rail)
        r = yh - y_rail
        return r if np.all(np.isfinite(r)) else np.full(len(td), 1e3)
    return res


def fit_ast_rail(ast: Node, rail: Rail, *, n_starts: int = 96, n_refine: int = 8,
                 hint_knots: list[float] | None = None, seed: int = 0) -> FitResult:
    rng = np.random.default_rng(seed)
    td = grid()
    y_rail = rail.spline(td)
    specs = collect_param_specs(ast)
    P = len(specs)
    if P == 0:
        return _result(ast, np.zeros(0), rail, td)
    r_max = _LN_INV_EPS / (td[1] - td[0])
    lo = np.array([-r_max if s.role == "rate" else s.lo for s in specs], float)
    hi = np.array([r_max if s.role == "rate" else s.hi for s in specs], float)
    modes = _fft_dominant_modes(td, y_rail)
    freq_idx = [i for i, s in enumerate(specs) if s.role == "freq"]
    knot_idx = [i for i, s in enumerate(specs) if s.role == "knot"]
    rate_idx = [i for i, s in enumerate(specs) if s.role == "rate"]

    B = max(n_starts, 32 * P)
    starts = np.empty((B, P))
    for b in range(B):
        for j, s in enumerate(specs):
            starts[b, j] = draw_param(rng, s)
        if b % 2 == 1:
            for i in rate_idx:
                starts[b, i] = rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(np.log(0.3), np.log(200.0)))
        if freq_idx and b < B * 3 // 4:
            for k_f, fi in enumerate(freq_idx):
                m_idx = min(k_f, len(modes) - 1) if b % 3 != 2 else int(rng.integers(len(modes)))
                w, ph = modes[m_idx]
                starts[b, fi] = float(np.clip(w * rng.uniform(0.9, 1.1), lo[fi], min(hi[fi], 1e6)))
                if fi + 1 < P and specs[fi + 1].role == "phase" and b % 2 == 0:
                    starts[b, fi + 1] = float(((ph + rng.uniform(-0.5, 0.5) + np.pi) % (2 * np.pi)) - np.pi)
        if knot_idx and hint_knots and b < B // 2:
            for k_i, ki in enumerate(knot_idx):
                starts[b, ki] = float(np.clip(hint_knots[min(k_i, len(hint_knots) - 1)] + rng.uniform(-0.08, 0.08), 0.01, 0.99))
    starts = np.clip(starts, lo, np.where(np.isfinite(hi), hi, 1e6))

    with np.errstate(all="ignore"):
        phi_b, _ = eval_basis_columns(ast, starts, td, t_dense=td)
        _, yh_b = solve_varpro(phi_b, y_rail)
    errs = np.sqrt(np.mean((yh_b - y_rail[None, :]) ** 2, axis=1))
    errs = np.where(np.isfinite(errs), errs, 1e9)
    order = np.argsort(errs)
    span = np.where(np.isfinite(hi - lo), np.maximum(hi - lo, 1e-6), 25.0)
    chosen: list[int] = []
    for idx in order:
        if len(chosen) >= n_refine:
            break
        if all(np.linalg.norm((starts[idx] - starts[c]) / span) > 0.05 for c in chosen):
            chosen.append(int(idx))

    res_fn = rail_residual_fn(ast, td, y_rail)
    best_th, best_e = starts[order[0]], float(errs[order[0]])
    for idx in chosen:
        try:
            r = least_squares(res_fn, starts[idx], bounds=(lo, hi), max_nfev=200, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            e = float(np.sqrt(np.mean(r.fun**2)))
            if e < best_e:
                best_e, best_th = e, np.clip(r.x, lo, hi)
        except Exception:
            continue
    return _result(ast, best_th, rail, td)


def _fourier(t, w, K):
    a = np.outer(t, np.arange(1, K + 1) * w)
    return np.column_stack([np.ones_like(t), np.cos(a), np.sin(a)])


def fit_periodic_rail(rail: Rail, k_max: int = 8) -> list[FitResult]:
    """rep_K and exp(rep_K) fit to the rail. One candidate per K (the judge picks K, not a dot hold-out)."""
    td = grid()
    y = rail.spline(td)
    modes = _fft_dominant_modes(td, y)
    out: list[FitResult] = []
    for K in range(1, k_max + 1):
        def res(v, K=K):
            A = _fourier(td, v[0], K)
            return A @ np.linalg.lstsq(A, y, rcond=None)[0] - y
        best = None
        for w0, _ in modes[:3]:
            try:
                r = least_squares(res, [w0], bounds=([0.5], [np.pi * N_GRID / 4]), xtol=1e-12, ftol=1e-12)
                if best is None or r.cost < best.cost:
                    best = r
            except Exception:
                continue
        if best is None:
            continue
        w = float(best.x[0])
        out.append(_result(Periodic(K), np.array([w]), rail, td))
        # exp(rep_K): seed in log domain, then fit to the rail
        z = np.log(y - y.min() + 0.1)
        c = np.linalg.lstsq(_fourier(td, w, K), z, rcond=None)[0]
        th0 = np.concatenate([[w], np.ravel(np.column_stack([c[1:K + 1], c[K + 1:]]))])
        ast = Exp(Periodic(K))
        try:
            sol = least_squares(rail_residual_fn(ast, td, y), th0, max_nfev=300, xtol=1e-12, ftol=1e-12, gtol=1e-12)
            out.append(_result(ast, sol.x, rail, td))
        except Exception:
            pass
    return out
