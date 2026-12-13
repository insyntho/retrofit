"""Honest sparse bench: truth-known ODE curves (never grammar archetypes) + thinned real PK.

Every case is a numerically integrated ODE (rtol 1e-10) with random parameters, windowed in the
system's own units (time constants / cycles), sampled sparsely. Nothing here is a closed form
copied from sampler.CURRICULUM_ARCHETYPES.

Axes
  interp   : fit on all n dots, error = RMSE(pred - truth) on a 400-pt grid over [t_0, t_n] / range(truth)
  forecast : fit on the dots in the first 75% of the window, error over the last 25% (same normalizer)
  pk_thin  : real PK subject thinned to 5 dots (first, last + 3 log-spread), error at the hidden dots / range

python -m krypton.eval.sparse_bench make OUT.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

N_DENSE = 400
FORECAST_FRAC = 0.75


def _sim(f, z0, t_end, t_burn=0.0, comp=0):
    sol = solve_ivp(f, (0.0, t_burn + t_end), z0, method="LSODA", rtol=1e-10, atol=1e-12, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return lambda t: sol.sol(t_burn + np.asarray(t))[comp]


def _pk_times(T, n, rng):
    """PK-style schedule: dense early, log-spaced later, first dot a bit after 0."""
    t0 = T * rng.uniform(0.01, 0.04)
    return np.geomspace(t0, T, n)


def _uniform_times(T, n, rng):
    jitter = rng.uniform(-0.15, 0.15, n) * (T / (n - 1))
    t = np.linspace(0, T, n) + jitter
    t[0], t[-1] = 0.0, T
    return np.sort(t)


# --------------------------------------------------------------------------- transients
def pk1_oral(rng):
    ka, ke = np.exp(rng.uniform(np.log(0.4), np.log(4))), np.exp(rng.uniform(np.log(0.05), np.log(0.4)))
    if ka < 1.5 * ke:
        ka = 1.5 * ke * rng.uniform(1.2, 3)
    f = _sim(lambda t, z: [-ka * z[0], ka * z[0] - ke * z[1]], [1.0, 0.0], 60 / ke, comp=1)
    return f, rng.uniform(3, 6) / ke, "pk"


def pk2_oral(rng):
    ka = np.exp(rng.uniform(np.log(0.5), np.log(5)))
    k10, k12, k21 = (np.exp(rng.uniform(np.log(a), np.log(b))) for a, b in ((0.05, 0.4), (0.1, 1.0), (0.05, 0.5)))
    f = _sim(lambda t, z: [-ka * z[0], ka * z[0] - (k10 + k12) * z[1] + k21 * z[2], k12 * z[1] - k21 * z[2]],
             [1.0, 0.0, 0.0], 80 / k10, comp=1)
    return f, rng.uniform(3, 6) / k10, "pk"


def mm_iv(rng):
    vmax, km = 1.0, np.exp(rng.uniform(np.log(0.03), np.log(3)))
    f = _sim(lambda t, z: [-vmax * z[0] / (km + z[0])], [1.0], 200)
    # time to fall to ~3% of C0
    tt = np.linspace(0, 200, 20001)
    T = float(tt[np.argmax(f(tt) < rng.uniform(0.02, 0.08))])
    return f, T, "pk"


def mm_oral(rng):
    ka, vmax, km = np.exp(rng.uniform(np.log(0.5), np.log(4))), 0.25, np.exp(rng.uniform(np.log(0.05), np.log(2)))
    f = _sim(lambda t, z: [-ka * z[0], ka * z[0] - vmax * z[1] / (km + z[1])], [1.0, 0.0], 200, comp=1)
    tt = np.linspace(0, 200, 20001)
    y = f(tt)
    i_pk = int(np.argmax(y))
    after = np.where((tt > tt[i_pk]) & (y < y[i_pk] * rng.uniform(0.03, 0.1)))[0]
    return f, float(tt[after[0]] if len(after) else 200), "pk"


def gompertz_ode(rng):
    # x' = r x ln(K/x) -- in closed form a Gompertz curve; kept as a sanity anchor (grammar should spell it)
    r, x0 = np.exp(rng.uniform(np.log(0.2), np.log(2))), np.exp(rng.uniform(np.log(1e-3), np.log(0.2)))
    f = _sim(lambda t, z: [r * z[0] * np.log(1.0 / z[0])], [x0], 40 / r)
    return f, rng.uniform(4, 7) / r, "uniform"


def theta_logistic(rng):
    # x' = r x (1 - x^th): Richards growth with random shape th
    r, th, x0 = rng.uniform(0.5, 2), np.exp(rng.uniform(np.log(0.3), np.log(4))), np.exp(rng.uniform(np.log(1e-3), np.log(0.1)))
    f = _sim(lambda t, z: [r * z[0] * (1 - z[0] ** th)], [x0], 60 / r)
    return f, rng.uniform(8, 14) / r, "uniform"


def sir_infected(rng):
    R0, g = rng.uniform(1.6, 5), 1.0
    b = R0 * g
    i0 = np.exp(rng.uniform(np.log(1e-4), np.log(1e-2)))
    f = _sim(lambda t, z: [-b * z[0] * z[1], b * z[0] * z[1] - g * z[1]], [1 - i0, i0], 200, comp=1)
    tt = np.linspace(0, 200, 20001)
    y = f(tt)
    i_pk = int(np.argmax(y))
    after = np.where((tt > tt[i_pk]) & (y < y[i_pk] * 0.05))[0]
    return f, float(tt[after[0]] if len(after) else 200), "uniform"


def duffing_damped(rng):
    zeta, w, eps = rng.uniform(0.05, 0.25), 1.0, rng.uniform(0.5, 3)
    f = _sim(lambda t, z: [z[1], -2 * zeta * w * z[1] - w**2 * z[0] - eps * z[0] ** 3], [rng.uniform(0.8, 1.5), 0.0], 200)
    return f, rng.uniform(3, 6) * 2 * np.pi, "cycles"


# --------------------------------------------------------------------------- oscillators (burned in)
def repressilator(rng):
    a = np.exp(rng.uniform(np.log(100), np.log(1000)))
    n, b, a0 = rng.uniform(2.0, 3.0), np.exp(rng.uniform(np.log(1), np.log(10))), a * 1e-3

    def f(t, z):
        m1, m2, m3, p1, p2, p3 = z
        return [-m1 + a / (1 + p3**n) + a0, -m2 + a / (1 + p1**n) + a0, -m3 + a / (1 + p2**n) + a0,
                -b * (p1 - m1), -b * (p2 - m2), -b * (p3 - m3)]

    return _sim(f, [1, 0, 0, 2, 1, 3], 400, t_burn=300, comp=3), None, "cycles"


def goodwin(rng):
    n, k = rng.uniform(10, 14), rng.uniform(0.1, 0.2)

    def f(t, z):
        x, y, w = z
        return [1 / (1 + w**n) - k * x, x - k * y, y - k * w]

    return _sim(f, [0.1, 0.2, 2.5], 1500, t_burn=1500, comp=0), None, "cycles"


def vdp(rng):
    mu = np.exp(rng.uniform(np.log(0.3), np.log(4)))
    return _sim(lambda t, z: [z[1], mu * (1 - z[0] ** 2) * z[1] - z[0]], [2.0, 0.0], 400, t_burn=200), None, "cycles"


def brusselator(rng):
    a, b = 1.0, rng.uniform(2.3, 3.5)
    return _sim(lambda t, z: [a + z[0] ** 2 * z[1] - (b + 1) * z[0], b * z[0] - z[0] ** 2 * z[1]], [1.0, 1.0], 400, t_burn=200), None, "cycles"


def fitzhugh(rng):
    I, eps = rng.uniform(0.4, 0.8), rng.uniform(0.05, 0.12)
    return _sim(lambda t, z: [z[0] - z[0] ** 3 / 3 - z[1] + I, eps * (z[0] + 0.7 - 0.8 * z[1])], [0.0, 0.0], 800, t_burn=400), None, "cycles"


def lotka(rng):
    al, be, ga, de = rng.uniform(0.6, 1.5), rng.uniform(0.6, 1.5), rng.uniform(0.6, 1.5), rng.uniform(0.6, 1.5)
    x0 = ga / de * rng.uniform(1.4, 2.5)
    return _sim(lambda t, z: [al * z[0] - be * z[0] * z[1], de * z[0] * z[1] - ga * z[1]], [x0, al / be], 400), None, "cycles"


TRANSIENTS = {"pk1_oral": pk1_oral, "pk2_oral": pk2_oral, "mm_iv": mm_iv, "mm_oral": mm_oral,
              "gompertz": gompertz_ode, "theta_logistic": theta_logistic, "sir": sir_infected,
              "duffing_damped": duffing_damped}
OSCILLATORS = {"repressilator": repressilator, "goodwin": goodwin, "vdp": vdp, "brusselator": brusselator,
               "fitzhugh": fitzhugh, "lotka": lotka}


def _period(f, t_max):
    tt = np.linspace(0, t_max, 40001)
    y = f(tt) - np.mean(f(tt))
    up = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return float(np.median(np.diff(tt[up]))) if len(up) >= 3 else None


def make_cases(seeds_per_class: int = 8, base_seed: int = 20261213) -> list[dict]:
    cases = []
    for ci, (name, gen) in enumerate({**TRANSIENTS, **OSCILLATORS}.items()):
        for s in range(seeds_per_class):
            rng = np.random.default_rng([base_seed, ci, s])
            for _attempt in range(20):
                try:
                    f, T, sched = gen(rng)
                    if name in OSCILLATORS:
                        P = _period(f, 300.0 if name != "goodwin" else 1400.0)
                        if P is None or not np.isfinite(P):
                            continue
                        cyc = rng.uniform(4, 7)
                        T = cyc * P
                    if T is None or not np.isfinite(T) or T <= 0:
                        continue
                    td = np.linspace(0, T, 4001)
                    yd = f(td)
                    if not np.all(np.isfinite(yd)) or np.ptp(yd) < 1e-9:
                        continue
                    break
                except Exception:
                    continue
            else:
                continue
            levels = ([("n5", 5), ("n8", 8)] if name in TRANSIENTS else [("d4", None), ("d8", None)])
            for lvl, n in levels:
                if name in OSCILLATORS:
                    per = 4 if lvl == "d4" else 8
                    n = int(round(per * T / P)) + 1
                    t = _uniform_times(T, n, rng)
                elif sched == "pk":
                    t = _pk_times(T, n, rng)
                else:
                    t = _uniform_times(T, n, rng)
                y = f(t)
                tg = np.linspace(t[0], t[-1], N_DENSE)
                cases.append({"id": f"{name}-{s}-{lvl}", "cls": name, "lvl": lvl,
                              "kind": "osc" if name in OSCILLATORS else "transient",
                              "t": t.tolist(), "y": y.tolist(), "tg": tg.tolist(), "yg": f(tg).tolist()})
    return cases


def thinned_pk(n_keep: int = 5) -> list[dict]:
    """Real PK subjects thinned to n_keep dots: first, last, + log-spread interior. Score = hidden dots."""
    from krypton.eval.boss_fight import _load_pk

    out = []
    for name in ("Theoph", "Indometh"):
        for sid, t, y in _load_pk(name):
            pos = t > 0
            t, y = t[pos], y[pos]
            if len(t) < n_keep + 3:
                continue
            idx = np.unique(np.round(np.geomspace(1, len(t), n_keep)).astype(int) - 1)
            hide = np.setdiff1d(np.arange(len(t)), idx)
            out.append({"id": f"{sid}-thin{n_keep}", "cls": name, "lvl": f"n{n_keep}", "kind": "pk_real",
                        "t": t[idx].tolist(), "y": y[idx].tolist(), "tg": t[hide].tolist(), "yg": y[hide].tolist()})
    return out


def split_forecast(c: dict) -> dict | None:
    """Fit on dots in the first 75% of the window; score dense on the last 25%."""
    t, y, tg, yg = (np.asarray(c[k]) for k in ("t", "y", "tg", "yg"))
    cut = t[0] + FORECAST_FRAC * (t[-1] - t[0])
    keep = t <= cut
    if keep.sum() < 4:
        return None
    m = tg > t[keep][-1]
    return {**c, "id": c["id"] + "-fc", "axis": "forecast", "t": t[keep].tolist(), "y": y[keep].tolist(),
            "tg": tg[m].tolist(), "yg": yg[m].tolist(), "range": float(np.ptp(yg))}


def all_cases(seeds_per_class: int = 8, base_seed: int = 20261213, real_pk: bool = True) -> list[dict]:
    base = make_cases(seeds_per_class, base_seed)
    out = []
    for c in base:
        out.append({**c, "axis": "interp", "range": float(np.ptp(c["yg"]))})
        fc = split_forecast(c)
        if fc:
            out.append(fc)
    for c in (thinned_pk() if real_pk else []):
        out.append({**c, "axis": "pk_thin", "range": float(np.ptp(np.r_[c["y"], c["yg"]]))})
    return out


def score(pred: np.ndarray, c: dict) -> float:
    p = np.asarray(pred, float)
    if not np.all(np.isfinite(p)):
        return float("nan")
    return float(np.sqrt(np.mean((p - np.asarray(c["yg"])) ** 2)) / max(c["range"], 1e-12))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        # eval split: base_seed 20261213 (+ real PK). calibration split: python ... make OUT 4 777 (no real PK)
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261213
        cs = all_cases(int(sys.argv[3]) if len(sys.argv) > 3 else 8, seed, real_pk=(seed == 20261213))
        json.dump(cs, open(sys.argv[2], "w"))
        from collections import Counter

        print(len(cs), Counter(c["axis"] for c in cs))
