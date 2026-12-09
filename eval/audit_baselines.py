"""Skeptic audit of the ODEBench end-to-end result: stronger interpolation baselines, splits that
don't use our model or the truth-based 'drawable' label, per-system wins/losses.

Run: python -m eval.audit_baselines --e2e e2e_v2.json --out DIR
"""

from __future__ import annotations

import argparse
import collections
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator  # noqa: E402

from eval.rune_odebench import N_PINS, odebench_tasks  # noqa: E402

BASE = ("natural cubic", "not-a-knot cubic", "pchip", "akima", "GP rbf", "GP matern52")


def baselines(tp, yp, tt):  # noqa: ANN001, ANN201
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern
    from sklearn.gaussian_process.kernels import ConstantKernel as C

    out = {"natural cubic": CubicSpline(tp, yp, bc_type="natural")(tt), "not-a-knot cubic": CubicSpline(tp, yp)(tt),
           "pchip": PchipInterpolator(tp, yp)(tt), "akima": Akima1DInterpolator(tp, yp)(tt)}
    for name, k in (("GP rbf", C(1.0) * RBF(0.2, (1e-3, 10))), ("GP matern52", C(1.0) * Matern(0.2, (1e-3, 10), nu=2.5))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp = GaussianProcessRegressor(k, alpha=1e-8, normalize_y=True, n_restarts_optimizer=3, random_state=0)
            out[name] = gp.fit(tp[:, None], yp).predict(tt[:, None])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = json.load(open(a.e2e))
    key = lambda r: (r["system"], r["const"], r["init"], r["species"])  # noqa: E731
    R = {key(r): r for r in rows if r.get("src") == "odebench" and "spline" in r.get("w1.0", {})}  # noqa: N806
    out = []
    for t in odebench_tasks():
        if key(t) not in R:
            continue
        tt = np.asarray(t["t"]) / 10
        y = np.asarray(t["y"])
        tp = np.linspace(0, 1, N_PINS)
        yp = np.interp(tp, tt, y)
        lo, sc = yp.min(), max(np.ptp(yp), 1e-12)
        yt = (y - lo) / sc
        e = {k: float(np.sqrt(np.mean((v - yt) ** 2)) / np.ptp(yt)) for k, v in baselines(tp, (yp - lo) / sc, tt).items()}
        out.append({"k": key(t), "desc": t["desc"], "dim": t["dim"], "retrofit": R[key(t)]["w1.0"]["reader composite loo"]["interp"], **e})
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out / "audit_baselines.json", "w"))
    meths = ("retrofit", "not-a-knot cubic", "GP rbf", "pchip", "natural cubic")
    cols = ("#257de0", "#999999", "#bbbbbb", "#d5d5d5", "#e6e6e6")
    groups = (("all", out), ("1-D systems", [x for x in out if x["dim"] == 1]), ("2-4-D systems", [x for x in out if x["dim"] > 1]))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for gi, (g, grp) in enumerate(groups):
        for mi, m in enumerate(meths):
            v = float(np.median([x[m] for x in grp]))
            xx = gi + (mi - 2) * 0.16
            ax.bar(xx, v, width=0.15, color=cols[mi], label=m if gi == 0 else None)
            ax.text(xx, v * 1.15, f"{100 * v:.2g}%", ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(3), [f"{g} (n={len(grp)})" for g, grp in groups])
    ax.set_title("median error inside the interval vs the true trajectory (lower = better), ODEBench, 15 exact dots", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out / "odebench_vs_interpolators.png", dpi=150)
    by = collections.defaultdict(list)
    for x in out:
        by[(x["k"][0], x["desc"])].append(x)
    lines = []
    for (sid, d), g in sorted(by.items()):
        o = np.median([x["retrofit"] for x in g])
        b = {m: np.median([x[m] for x in g]) for m in BASE}
        bm = min(b, key=b.get)
        lines.append(f"| {sid} | {d[:50]} | {o:.3%} | {b['not-a-knot cubic']:.3%} | {b[bm]:.3%} ({bm}) |")
    (a.out / "per_system.md").write_text("| id | system | retrofit | not-a-knot cubic | best of 6 baselines |\n|---|---|---|---|---|\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
