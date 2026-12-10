"""Runesmaxx: which rune factors buy the most coverage of real ODE shapes?

The alphabet today is Rune(y, x, m, osc): y in {plain, log, logit}, x in {plain, log}, m in {1, 2},
osc bool (24 runes). Each factor is a chart that straightens a family. This script adds candidate
factor values one at a time and asks, on ODEBench, how many trajectories each new value lets an
equation match INSIDE the observed window (dense truth, not the pins) from 15 exact dots.

Candidates (each is one new value of one factor, so the alphabet stays a product of small menus):
  y = power    c0 + c1 (1 + k u)^p [+ c2 (1 + k2 u)^p2]     algebraic / reciprocal / blow-up
  x = warp     u = expm1(-k t) / expm1(-k)                    saturating (k>0) or racing (k<0) clock
  m = 3        three terms of the chart (cubic / 3 exps / 3 sigmoids)
  osc = h2,h3  wave with 2 or 3 harmonics (non-sinusoidal cycles, linear in the coefficients)
  osc = warp   wave on a warped phase  2 pi f u + b sin(2 pi f u)  (lopsided, relaxation-like)
  env = free   wave envelope picked on its own (const | exp | sig), not tied to y

Every family is fitted by variable projection (linear coefficients solved exactly per guess of
the nonlinear ones) + multistart bounded least squares, like src/reader/rune_fit.py. Per series we
store, for every family, the dense in-window NRMSE, the extrapolation NRMSE and the BIC on the
pins, so any subset of the alphabet can be scored offline:
  oracle   best family by dense truth   = what the alphabet CAN express (ceiling)
  bic      best family by BIC on pins    = what dots-only selection actually gets

Usage:
  modal run eval/runesmaxx.py --out /tmp/rm/runesmaxx.json
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import modal
import numpy as np

N_PINS = 15
WINDOWS = (1.0, 0.7)
ENV_OF_Y = {"plain": "const", "log": "exp", "logit": "sig", "power": "exp"}


# ------------------------------------------------------------------------------- grammar


def families() -> list[tuple[str, str, int, str, str]]:
    """(y, x, m, osc, env). osc in {none, sin, h2, h3, pwarp}; env only matters when osc != none."""
    fam = []
    for y in ("plain", "log", "logit", "power"):
        for x in ("plain", "log", "warp"):
            for m in (1, 2, 3):
                for osc in ("none", "sin", "h2", "h3", "pwarp"):
                    envs = ["-"] if osc == "none" else ["const", "exp", "sig"]
                    for env in envs:
                        fam.append((y, x, m, osc, env))
    # one candidate at a time: today's 24 + every family that uses exactly one new factor value
    return [f for f in fam if len(tags(f)) <= 1]


def tags(f: tuple) -> set[str]:
    """Which candidate factor values a family uses (empty = today's 24 runes)."""
    y, x, m, osc, env = f
    t = set()
    if y == "power":
        t.add("y=power")
    if x == "warp":
        t.add("x=warp")
    if m == 3:
        t.add("m=3")
    if osc in ("h2", "h3", "pwarp"):
        t.add(f"osc={osc}")
    if osc != "none" and env != ENV_OF_Y[y]:
        t.add("env=free")
    return t


def key(f: tuple) -> str:
    y, x, m, osc, env = f
    return f"{y}-{x}-m{m}" + ("" if osc == "none" else f"-{osc}/{env}")


def _sig(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def layout(f: tuple) -> list[tuple[str, float, float, float]]:
    """Nonlinear parameters: (name, lo, hi, default)."""
    y, x, m, osc, env = f
    nl: list[tuple[str, float, float, float]] = []
    if x == "log":
        nl.append(("lt0", -3.0, 0.7, -1.0))
    elif x == "warp":
        nl.append(("kw", -8.0, 30.0, 3.0))
    for i in range(1, m + 1):
        if y == "log":
            nl.append((f"k{i}", -30.0, 30.0, [-3.0, -12.0, 3.0][i - 1]))
        elif y == "logit":
            nl += [(f"r{i}", -80.0, 80.0, [12.0, -12.0, 12.0][i - 1]), (f"a{i}", -0.3, 1.3, [0.3, 0.6, 0.85][i - 1])]
        elif y == "power":
            nl += [(f"q{i}", -0.98, 60.0, [2.0, 8.0, 0.5][i - 1]), (f"p{i}", -4.0, 4.0, [-1.0, 0.5, 2.0][i - 1])]
    if osc != "none":
        nl.append(("f", 0.4, 14.0, 2.0))
        if osc == "pwarp":
            nl.append(("b", -0.95, 0.95, 0.4))
        if env == "exp":
            nl.append(("lam", -8.0, 8.0, 1.0))
        elif env == "sig":
            nl += [("re", -60.0, 60.0, 10.0), ("ae", -0.3, 1.3, 0.5)]
    return nl


def design(f: tuple, p: dict[str, float], t: np.ndarray) -> np.ndarray:
    y, x, m, osc, env = f
    if x == "log":
        t0 = 10.0 ** p["lt0"]
        u = np.log1p(np.maximum(t, -0.999 * t0) / t0) / math.log1p(1.0 / t0)
    elif x == "warp":
        k = p["kw"]
        u = t if abs(k) < 1e-6 else np.expm1(np.clip(-k * t, -60, 60)) / math.expm1(-k)
    else:
        u = t
    cols = [np.ones_like(t)]
    for i in range(1, m + 1):
        if y == "plain":
            cols.append(u ** i)
        elif y == "log":
            cols.append(np.exp(np.clip(p[f"k{i}"] * u, -60, 60)))
        elif y == "logit":
            cols.append(_sig(p[f"r{i}"] * (u - p[f"a{i}"])))
        else:
            base = np.maximum(1.0 + p[f"q{i}"] * u, 1e-6)
            cols.append(np.exp(np.clip(p[f"p{i}"] * np.log(base), -60, 60)))
    if osc != "none":
        if env == "const":
            e = np.ones_like(u)
        elif env == "exp":
            e = np.exp(np.clip(-p["lam"] * u, -60, 60))
        else:
            e = _sig(p["re"] * (u - p["ae"]))
        w = 2.0 * math.pi * p["f"] * u
        if osc == "pwarp":
            w = w + p["b"] * np.sin(w)
        nh = {"sin": 1, "pwarp": 1, "h2": 2, "h3": 3}[osc]
        for h in range(1, nh + 1):
            cols += [e * np.sin(h * w), e * np.cos(h * w)]
    return np.stack(cols, 1)


def _solve(A: np.ndarray, yv: np.ndarray) -> np.ndarray:  # noqa: N803
    sc = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
    c, *_ = np.linalg.lstsq(A / sc, yv, rcond=None)
    return c / sc


def fit(f: tuple, t: np.ndarray, yv: np.ndarray, starts: int = 12, seed: int = 0):  # noqa: ANN201
    """Variable projection + multistart. Returns (predict fn, rss, n_params)."""
    from scipy.optimize import least_squares

    nl = layout(f)
    names = [n for n, *_ in nl]
    lo = np.array([a for _, a, _, _ in nl])
    hi = np.array([b for _, _, b, _ in nl])
    df = np.array([d for *_, d in nl])
    if "f" in names:  # Nyquist cap on the fundamental, same as rune_fit
        hi[names.index("f")] = max(0.5, min(14.0, 0.5 * (t.size - 1) / max(float(np.ptp(t)), 1e-9)))
    df = np.clip(df, lo, hi)

    def resid(th):  # noqa: ANN001, ANN202
        A = design(f, dict(zip(names, th, strict=True)), t)  # noqa: N806
        return A @ _solve(A, yv) - yv

    n_lin = design(f, dict(zip(names, df, strict=True)), t).shape[1]
    if not nl:
        A = design(f, {}, t)  # noqa: N806
        c = _solve(A, yv)
        return (lambda tt, c=c: design(f, {}, tt) @ c), float(np.sum((A @ c - yv) ** 2)), n_lin
    rng = np.random.default_rng(seed)
    inits = [df] + [lo + (hi - lo) * rng.random(len(nl)) for _ in range(starts - 1)]
    if "f" in names:
        fi = names.index("f")
        grid = np.linspace(lo[fi], hi[fi], 80)
        seeded = []
        for th in inits[:6]:
            costs = []
            for fr in grid:
                q = th.copy()
                q[fi] = fr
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
        best = (float(np.sum(resid(df) ** 2)), df)
    p = dict(zip(names, best[1], strict=True))
    c = _solve(design(f, p, t), yv)
    return (lambda tt, p=p, c=c: design(f, p, tt) @ c), best[0], n_lin + len(nl)


def bic(rss: float, n: int, k: int, floor: float = 1e-3) -> float:
    return n * math.log(max(rss / n, floor * floor)) + k * math.log(n)


# ------------------------------------------------------------------------------- per series


def run_series(task: dict[str, Any], fams: list[tuple]) -> dict[str, Any]:
    from scipy.interpolate import CubicSpline

    t_all, y_all = np.asarray(task["t"], float), np.asarray(task["y"], float)
    out = {k: v for k, v in task.items() if k not in ("t", "y")}
    t_n = (t_all - t_all[0]) / float(t_all[-1] - t_all[0])
    rng_true = max(float(np.ptp(y_all)), 1e-12)
    for w in WINDOWS:
        tp = np.linspace(0.0, w, N_PINS)
        yp = np.interp(tp, t_n, y_all)
        lo, sc = float(yp.min()), max(float(np.ptp(yp)), 1e-12)
        ypn, tpn, tdn = (yp - lo) / sc, tp / w, t_n / w
        inside, outside = tdn <= 1.0 + 1e-9, tdn > 1.0 + 1e-9
        ytrue, rng_n = (y_all - lo) / sc, rng_true / sc

        def score(pred: np.ndarray) -> tuple[float, float | None]:
            e_in = float(np.sqrt(np.mean((pred[inside] - ytrue[inside]) ** 2)) / rng_n)
            e_out = None
            if outside.any():
                e_out = float(min(np.sqrt(np.mean((pred[outside] - ytrue[outside]) ** 2)) / rng_n, 10.0))
            return e_in, e_out

        rows = {}
        for f in fams:
            t0 = time.time()
            try:
                fn, rss, k = fit(f, tpn, ypn)
                pr = fn(tdn)
                if not np.all(np.isfinite(pr)):
                    raise ValueError("nonfinite")
                e_in, e_out = score(pr)
                # rune + interpolated residual: g passes through every (exact) pin; its error is the
                # spline error of (f - rune), so it beats the bare spline whenever f - rune is smoother
                res_sp = CubicSpline(tpn, ypn - fn(tpn), bc_type="natural")
                g_in, _ = score(pr + res_sp(tdn))
                xx = np.linspace(0.0, 1.0, 401)
                rough = float(np.trapezoid(res_sp(xx, 2) ** 2, xx))
                rows[key(f)] = [e_in, e_out, bic(rss, N_PINS, k), round(time.time() - t0, 3), g_in, rough]
            except Exception as exc:  # noqa: BLE001
                rows[key(f)] = [None, None, None, repr(exc)[:80]]
        sp = CubicSpline(tpn, ypn, bc_type="natural", extrapolate=True)
        xx = np.linspace(0.0, 1.0, 401)
        out[f"w{w}"] = {"fams": rows, "spline": list(score(sp(tdn))),
                        "spline_rough": float(np.trapezoid(sp(xx, 2) ** 2, xx))}
    return out


# ------------------------------------------------------------------------------- modal

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.0", "scipy>=1.14")
    .env({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    .add_local_python_source("eval")
)
app = modal.App("retrofit-runesmaxx")


@app.function(image=IMAGE, cpu=1.0, memory=1024, timeout=3600, max_containers=40)
def run_remote(task: dict[str, Any], fam_keys: list[list]) -> dict[str, Any]:
    try:
        return run_series(task, [tuple(f) for f in fam_keys])
    except Exception as exc:  # noqa: BLE001
        return {k: v for k, v in task.items() if k not in ("t", "y")} | {"error": repr(exc)}


@app.local_entrypoint()
def main(tasks: str = "/tmp/rm/ode_tasks.json", out: str = "/tmp/rm/runesmaxx.json", limit: int = 0,
         split: int = 4) -> None:
    ts = json.load(open(tasks))
    if limit:
        ts = ts[:limit]
    for i, t in enumerate(ts):
        t["idx"] = i
    fams = [list(f) for f in families()]
    # split each series' families into chunks so the fan-out stays short and even
    chunks = [fams[i::split] for i in range(split)]
    jobs = [(t, c) for t in ts for c in chunks]
    print(f"{len(ts)} series x {len(fams)} families = {len(ts) * len(fams)} fits x {len(WINDOWS)} windows", flush=True)
    t0 = time.time()
    merged: dict[int, dict[str, Any]] = {}
    for n_done, r in enumerate(run_remote.starmap(jobs, order_outputs=False), 1):
        m = merged.setdefault(r["idx"], {k: v for k, v in r.items() if not k.startswith("w")})
        for w in WINDOWS:
            if f"w{w}" in r:
                d = m.setdefault(f"w{w}", {k: v for k, v in r[f"w{w}"].items() if k != "fams"} | {"fams": {}})
                d["fams"].update(r[f"w{w}"]["fams"])
        if n_done % 60 == 0 or n_done == len(jobs):  # checkpoint: a stopped app keeps what finished
            json.dump(list(merged.values()), open(out, "w"))
            print(f"{n_done}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}")
