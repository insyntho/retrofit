"""Stage II for the repeat operator rep_K(ε) (Fourier motif, one shared period) and exp(rep_K(ε)).

Why it exists (measured on the sparse bench, interp axis, oscillators):
  every beam tree refit on the DENSE TRUE curve still misses by .042 median (best case .009),
  so no picker or fitter fix can reach .005: the grammar can't spell a non-sinusoidal limit cycle.
  A smooth periodic orbit has Fourier coefficients that decay geometrically, so rep_K converges to it;
  K is the only structural choice and it is made by exact leave-one-out on the dots (no weights).

Identifiability: rep_K has 2K+2 numbers (w, intercept, 2K amplitudes). We only offer K with 2K+3 <= n-1,
so every K that is offered can be cross-validated. Dots that are not phase-locked to the period sample
different phases on each cycle, which is what makes high K identifiable from few dots per cycle.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from krypton.stage2.fitting.fitter import FitResult, _finalize, dot_residual_fn
from krypton.grammar.ast import Exp, Periodic
from krypton.stage1.preprocess.rail import Rail


def _basis(t, w, K):
    a = np.outer(t, np.arange(1, K + 1) * w)
    return np.column_stack([np.ones_like(t), np.cos(a), np.sin(a)])


def _loo_linear(t, z, w, K):
    """Exact LOO RMSE of the linear Fourier fit at fixed w (hat matrix, exact for a linear model)."""
    A = _basis(t, w, K)
    if A.shape[1] > len(t) - 2:
        return np.inf
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    U = U[:, s > 1e-9 * s[0]]
    h = (U**2).sum(1)
    r = z - U @ (U.T @ z)
    return float(np.sqrt(np.mean((r / np.maximum(1 - h, 1e-2)) ** 2)))


def _best_w_K(t, z, n_grid=600):
    """Choose (w, K) by exact LOO: coarse w grid with K=1, then refine w per K around the best few."""
    n = len(t)
    k_max = (n - 3) // 2
    if k_max < 1:
        return None
    ws = 2 * np.pi / np.geomspace(1 / 1.2, 2.2 / n, n_grid)  # box units, t in [0, 1]
    l1 = np.array([_loo_linear(t, z, w, 1) for w in ws])
    cand = ws[np.argsort(l1)[:5]]
    best = (np.inf, None)
    for w0 in cand:
        for K in range(1, k_max + 1):
            r = minimize_scalar(lambda v: _loo_linear(t, z, v, K), bounds=(w0 * 0.97, w0 * 1.03),
                                method="bounded", options={"xatol": 1e-8})
            if r.fun < best[0]:
                best = (float(r.fun), (float(r.x), K))
    return best


def fit_periodic_candidates(rail: Rail) -> list[FitResult]:
    t, y = rail.t_dots, rail.y_dots
    td = np.linspace(0.0, 1.0, 256)
    out: list[FitResult] = []
    lin = _best_w_K(t, y)
    if lin is None:
        return out
    w, K = lin[1]
    out.append(_finalize(Periodic(K), np.array([w]), rail, td))

    # exp(rep_K): seed in log domain (shift so the curve is positive; shift is then free via the intercept)
    best = (np.inf, None)
    for delta in (0.02, 0.1, 0.5):
        z = np.log(y - y.min() + delta)
        r = _best_w_K(t, z)
        if r is None:
            continue
        w, K = r[1]
        A = _basis(t, w, K)
        c = np.linalg.lstsq(A, z, rcond=None)[0]
        th0 = np.concatenate([[w], np.ravel(np.column_stack([c[1:K + 1], c[K + 1:]]))])
        ast = Exp(Periodic(K))
        res = dot_residual_fn(ast, t, y, td)
        try:
            with np.errstate(all="ignore"):
                sol = least_squares(res, th0, max_nfev=400, xtol=1e-12, ftol=1e-12, gtol=1e-12)
            th = sol.x
        except Exception:
            th = th0
        # rank seeds by the same LOO used to pick K (log-domain LOO scaled back to y units)
        score = r[0] * float(np.median(y - y.min() + delta))
        if score < best[0]:
            best = (score, (ast, th))
    if best[1] is not None:
        out.append(_finalize(best[1][0], best[1][1], rail, td))
    return out
