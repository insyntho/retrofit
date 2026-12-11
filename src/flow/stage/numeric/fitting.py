"""Parameter fitting on the dots: nonlinear constants by search + least squares, linear exact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from lib.grammar import Template


@dataclass
class Fit:
    template: Template
    q: np.ndarray
    c: np.ndarray
    sse: float

    def __call__(self, tn):
        with np.errstate(all="ignore"):
            return self.template(tn, self.q, self.c)


def _project(T, t, y, q):
    with np.errstate(all="ignore"):
        A = T.columns(t, q)
    if not np.all(np.isfinite(A)):
        return None, np.inf
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = A @ c - y
    return c, float(r @ r)


def fit(T: Template, t, y, starts: int = 300, refine: int = 4, seed: int = 0) -> Fit:
    t, y = np.asarray(t, float), np.asarray(y, float)
    if not T.q:
        c, sse = _project(T, t, y, np.array([]))
        return Fit(T, np.array([]), c, sse)
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(starts):
        q = T.sample_q(rng)
        c, sse = _project(T, t, y, q)
        if c is not None:
            pool.append((sse, q))
    pool.sort(key=lambda z: z[0])
    best = (pool[0][0], pool[0][1]) if pool else (np.inf, T.sample_q(rng))
    for _, q0 in pool[:refine]:

        def res(lq, q0=q0):
            q = _unlog(T, lq, q0)
            with np.errstate(all="ignore"):
                A = T.columns(t, q)
            if not np.all(np.isfinite(A)):
                return np.full_like(y, 1e3)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            return A @ c - y

        try:
            lo, hi = _bounds(T)
            x0 = np.clip(_log(T, q0), lo + 1e-9, hi - 1e-9)
            sol = least_squares(res, x0, bounds=(lo, hi), method="trf", max_nfev=400)
            q = _unlog(T, sol.x, q0)
            if T.constraint is None or T.constraint(dict(zip(T.q, q, strict=False))):
                sse = float(np.sum(sol.fun**2))
                if sse < best[0]:
                    best = (sse, q)
        except Exception:
            pass
    c, sse = _project(T, t, y, best[1])
    return Fit(T, best[1], c, sse)


def _log(T, q):
    return np.array(
        [np.log(abs(v)) if spec[2] in ("log", "slog") else v for v, spec in zip(q, T.q.values(), strict=False)]
    )


def _unlog(T, lq, ref):
    return np.array(
        [
            np.sign(r) * np.exp(v) if spec[2] in ("log", "slog") else v
            for v, r, spec in zip(lq, ref, T.q.values(), strict=False)
        ]
    )


def _bounds(T, widen: float = 2.0, pad: float = 0.1):
    lo, hi = [], []
    for a, b, kind in T.q.values():
        if kind in ("log", "slog"):
            lo.append(np.log(a / widen))
            hi.append(np.log(b * widen))
        else:
            lo.append(a - pad)
            hi.append(b + pad)
    return np.array(lo), np.array(hi)
