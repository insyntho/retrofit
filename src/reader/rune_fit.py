"""Stage II for runes: turn a read rune into an equation by fitting its parameters.

Every Rune(y, x, m, osc) is a parametric family (same grammar as eval.human_battery):

  u      = t                                   (x = plain)
         = log(1 + t/t0) / log(1 + 1/t0)       (x = log)
  base   = c0 + c1 u [+ c2 u^2]                (y = plain, m = 1 [2])
         = c0 + c1 exp(k1 u) [+ c2 exp(k2 u)]  (y = log)
         = c0 + c1 sig(r1 (u - a1)) [+ c2 sig(r2 (u - a2))]   (y = logit)
  osc    + env(u) (s sin(2 pi f u) + c cos(2 pi f u)),  env = 1 | exp(-lam u) | sig(re (u - ae))

Linear coefficients are solved exactly for each guess of the nonlinear ones (variable
projection), the nonlinear ones by multistart bounded least squares. Time is the observed
window mapped to [0, 1]; predictions past 1 are extrapolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

Y_AXES = ("plain", "log", "logit")
X_AXES = ("plain", "log")
RUNES = [(y, x, m, o) for y in Y_AXES for x in X_AXES for m in (1, 2) for o in (False, True)]


def rune_key(r) -> str:  # noqa: ANN001
    y, x, m, o = r
    return f"{y}-{x}-m{m}{'-osc' if o else ''}"


def _sig(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _layout(r):  # noqa: ANN001, ANN202
    """Nonlinear parameter names with (lo, hi) bounds."""
    y, x, m, o = r
    nl: list[tuple[str, float, float]] = []
    if x == "log":
        nl.append(("lt0", -3.0, 0.7))
    if y == "log":
        nl += [("k1", -30.0, 30.0)] + ([("k2", -30.0, 30.0)] if m == 2 else [])
    elif y == "logit":
        nl += [("r1", -80.0, 80.0), ("a1", -0.3, 1.3)]
        if m == 2:
            nl += [("r2", -80.0, 80.0), ("a2", -0.3, 1.3)]
    if o:
        nl.append(("f", 0.4, 14.0))
        if y == "log":
            nl.append(("lam", -8.0, 8.0))
        elif y == "logit":
            nl += [("re", -60.0, 60.0), ("ae", -0.3, 1.3)]
    return nl


def _design(r, p: dict[str, float], t: np.ndarray) -> np.ndarray:  # noqa: ANN001
    y, x, m, o = r
    if x == "log":
        t0 = 10.0 ** p["lt0"]
        u = np.log1p(np.maximum(t, -0.999 * t0) / t0) / math.log1p(1.0 / t0)
    else:
        u = t
    cols = [np.ones_like(t)]
    if y == "plain":
        cols.append(u)
        if m == 2:
            cols.append(u * u)
    elif y == "log":
        cols.append(np.exp(np.clip(p["k1"] * u, -60, 60)))
        if m == 2:
            cols.append(np.exp(np.clip(p["k2"] * u, -60, 60)))
    else:
        cols.append(_sig(p["r1"] * (u - p["a1"])))
        if m == 2:
            cols.append(_sig(p["r2"] * (u - p["a2"])))
    if o:
        if y == "plain":
            env = np.ones_like(u)
        elif y == "log":
            env = np.exp(np.clip(-p["lam"] * u, -60, 60))
        else:
            env = _sig(p["re"] * (u - p["ae"]))
        w = 2.0 * math.pi * p["f"] * u
        cols += [env * np.sin(w), env * np.cos(w)]
    return np.stack(cols, 1)


@dataclass
class Fit:
    rune: tuple
    params: dict[str, float]
    coef: np.ndarray
    rss: float
    n_params: int

    def __call__(self, t: np.ndarray) -> np.ndarray:
        return _design(self.rune, self.params, np.asarray(t, float)) @ self.coef

    def bic(self, n: int, floor: float = 1e-3) -> float:
        return n * math.log(max(self.rss / n, floor * floor)) + self.n_params * math.log(n)


def _solve(A: np.ndarray, yv: np.ndarray) -> np.ndarray:  # noqa: N803
    sc = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
    c, *_ = np.linalg.lstsq(A / sc, yv, rcond=None)
    return c / sc


def fit_rune(r, t: np.ndarray, yv: np.ndarray, starts: int = 12, seed: int = 0) -> Fit:  # noqa: ANN001
    """Fit one rune family to (t in [0,1], y) by variable projection + multistart."""
    nl = _layout(r)
    names = [n for n, *_ in nl]
    lo = np.array([a for _, a, _ in nl])
    hi = np.array([b for *_, b in nl])
    if "f" in names:  # no wave faster than the pins can carry (Nyquist): above it, aliases fit too
        hi[names.index("f")] = max(0.5, min(14.0, 0.5 * (t.size - 1) / max(float(np.ptp(t)), 1e-9)))
    n_lin = _design(r, {n: 0.5 * (a + b) for n, a, b in nl} | ({"lt0": -1.0} if "lt0" in names else {}), t).shape[1]

    def resid(th):  # noqa: ANN001, ANN202
        p = dict(zip(names, th, strict=True))
        A = _design(r, p, t)  # noqa: N806
        return A @ _solve(A, yv) - yv

    if not nl:
        A = _design(r, {}, t)  # noqa: N806
        c = _solve(A, yv)
        return Fit(r, {}, c, float(np.sum((A @ c - yv) ** 2)), n_lin)
    rng = np.random.default_rng(seed)
    default = np.array([{"lt0": -1.0, "k1": -3.0, "k2": -12.0, "r1": 12.0, "a1": 0.4, "r2": -12.0, "a2": 0.7,
                         "f": 2.0, "lam": 1.0, "re": 10.0, "ae": 0.5}[n] for n in names])
    inits = [default] + [lo + (hi - lo) * rng.random(len(nl)) for _ in range(starts - 1)]
    if "f" in names:
        # Frequency is the hard one (many local minima): scan it on a grid for each start and
        # keep the best few, so every start begins in the right valley.
        fi = names.index("f")
        grid = np.linspace(lo[fi], hi[fi], 80)
        seeded = []
        for th in inits[:6]:
            costs = []
            for f in grid:
                q = th.copy()
                q[fi] = f
                costs.append(float(np.sum(resid(q) ** 2)))
            for j in np.argsort(costs)[:3]:
                q = th.copy()
                q[fi] = grid[j]
                seeded.append(q)
        inits = seeded + inits[6:]
    best = None
    for th0 in inits:
        try:
            sol = least_squares(resid, th0, bounds=(lo, hi), method="trf", max_nfev=200 * len(nl))
        except Exception:  # noqa: BLE001
            continue
        cost = float(np.sum(sol.fun ** 2))
        if np.isfinite(cost) and (best is None or cost < best[0]):
            best = (cost, sol.x)
    if best is None:
        th = 0.5 * (lo + hi)
        best = (float(np.sum(resid(th) ** 2)), th)
    p = dict(zip(names, best[1], strict=True))
    A = _design(r, p, t)  # noqa: N806
    return Fit(r, p, _solve(A, yv), best[0], n_lin + len(nl))


def pick(fits: list[Fit], n: int) -> Fit:
    return min(fits, key=lambda f: f.bic(n))


def loo_rmse(f: Fit, t: np.ndarray, yv: np.ndarray) -> float:
    """Leave-one-out error: drop each dot, refit (warm start from the full fit), predict it.

    This is the honest test of "does g match f BETWEEN the dots": a family that only threads the
    pins by wiggling fails it, one that has the right shape passes it.
    """
    if f.n_params > t.size - 2:
        # Too many knobs for the dots: it can thread any n-1 of them, so leave-one-out (warm
        # started) can't catch it. Such a family isn't identifiable from these dots: reject.
        return float("inf")
    nl = _layout(f.rune)
    names = [n for n, *_ in nl]
    lo = np.array([a for _, a, _ in nl])
    hi = np.array([b for *_, b in nl])
    if "f" in names:
        hi[names.index("f")] = f.params.get("f", hi[names.index("f")]) * 1.5 + 0.5
    th = np.array([f.params[n] for n in names]) if nl else None
    errs = []
    for i in range(t.size):
        keep = np.ones(t.size, bool)
        keep[i] = False
        tk, yk = t[keep], yv[keep]
        p = {}
        if nl:
            def resid(q, tk=tk, yk=yk):  # noqa: ANN001, ANN202
                A = _design(f.rune, dict(zip(names, q, strict=True)), tk)  # noqa: N806
                return A @ _solve(A, yk) - yk
            q0 = np.clip(th, lo + 1e-9, hi - 1e-9)
            try:
                q = least_squares(resid, q0, bounds=(lo, hi), method="trf", max_nfev=60 * len(nl)).x
            except Exception:  # noqa: BLE001
                q = q0
            p = dict(zip(names, q, strict=True))
        A = _design(f.rune, p, tk)  # noqa: N806
        c = _solve(A, yk)
        errs.append(float((_design(f.rune, p, t[i : i + 1]) @ c)[0] - yv[i]))
    return float(np.sqrt(np.mean(np.square(np.clip(errs, -10, 10)))))
