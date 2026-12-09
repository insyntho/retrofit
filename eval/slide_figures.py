"""Slide figures: the whole pipeline on a few curves, and the end-to-end scoreboard.

  fig_pipeline: per row, dots -> dreptele -> string | moment (signed bend) + heat (short steady
                cabin = stroke width) | reader's top runes | fitted equation vs the true
                trajectory (observed 70% shaded, last 30% predicted)
  fig_scores:   ODEBench end-to-end: share of trajectories within 5% NRMSE, per method

Run: python -m eval.slide_figures --ckpt reader.pt --e2e e2e.json --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def _examples():  # noqa: ANN202
    from eval.human_battery import make_one, rune_spec
    from eval.rune_odebench import odebench_tasks

    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 400)
    spec, *_ = make_one(rng, lambda k: rune_spec(rng, "logit", "plain", 2, False, k), (15, 15))
    ex = [("synthetic rune: logit, m=2 (rise then fall)", t, spec.fn(t))]
    tasks = odebench_tasks()
    for key, sp in (("damped", 0), ("Lotka", 0), ("RC-circuit (charging", 0)):
        hit = [x for x in tasks if key.lower() in x["desc"].lower() and x["species"] == sp]
        if hit:
            h = hit[0]
            ex.append((f"ODEBench #{h['system']}: {h['desc']}", np.asarray(h["t"]) / 10.0, np.asarray(h["y"])))
    return ex


def fig_pipeline(ckpt: str, width: int, out: Path, w: float = 0.7, n_pins: int = 15) -> Path:
    from lib import build_curve, build_trace
    from src.reader.data import steady_cabins
    from src.reader.rune_fit import RUNES, fit_rune, loo_rmse, rune_key

    from eval.rune_odebench import _reader, _rune_probs

    model = _reader(open(ckpt, "rb").read(), width)
    ex = _examples()
    fig, axes = plt.subplots(len(ex), 4, figsize=(17, 3.1 * len(ex)), gridspec_kw={"width_ratios": [1.2, 1.2, 0.8, 1.3]})
    heat_rows = []
    for r, (name, t, y) in enumerate(ex):
        tp = np.linspace(0, w, n_pins)
        yp = np.interp(tp, t, y)
        lo, sc = yp.min(), max(np.ptp(yp), 1e-12)
        tpn, ypn = tp / w, (yp - lo) / sc
        curve = build_curve(build_trace(tpn, ypn, output_name="y"))
        ride = curve.ride

        ax = axes[r, 0]
        ax.plot(curve.trace.tau, curve.trace.u_mean, color=ORANGE, lw=1, label="dreptele")
        ax.plot(curve.time, curve.height, color=BLUE, lw=2, label="string")
        ax.plot(curve.trace.tau, curve.trace.u_mean, "o", color=INK, ms=4, label="dots")
        ax.set_title(f"{name}\n1. dots → dreptele → string", loc="left", fontsize=9, color=INK)
        ax.set_yticks([])
        if r == 0:
            ax.legend(fontsize=8, frameon=False)

        ax = axes[r, 1]
        tt = np.interp(ride.distance, ride.distance, ride.time)
        tt = (tt - tt[0]) / max(tt[-1] - tt[0], 1e-12)
        mom = np.arcsinh(ride.bend / 4.0)
        mom = mom / max(np.abs(mom).max(), 1e-12)
        ax.fill_between(tt, 0.55, 0.55 + 0.4 * mom, where=mom >= 0, color=BLUE, lw=0)
        ax.fill_between(tt, 0.55, 0.55 + 0.4 * mom, where=mom < 0, color=ORANGE, lw=0)
        ax.axhline(0.55, color="#bbbbbb", lw=0.6)
        cab_s, _ = steady_cabins(ride.distance, ride.bend, normalize=False)
        heat_rows.append((ax, tt, np.arcsinh(cab_s)))
        ax.text(0.0, 1.0, "moment (signed bend)", fontsize=8, color=INK2, va="bottom")
        ax.text(0.0, -0.05, "heat = short cabin wobble (stroke width, same scale every row)", fontsize=8, color=INK2, va="bottom")
        ax.set_ylim(-0.9, 1.1)
        ax.set_yticks([])
        ax.set_title("2. ride the string: moment + heat", loc="left", fontsize=9, color=INK)

        ax = axes[r, 2]
        probs, _ = _rune_probs(model, tpn, ypn)
        order = np.argsort(-probs)[:4][::-1]
        ax.barh(range(4), probs[order], color=[BLUE if i == 3 else "#9dc8f7" for i in range(4)], height=0.6)
        ax.set_yticks(range(4), [rune_key(RUNES[i]) for i in order], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title("3. reader: which rune?", loc="left", fontsize=9, color=INK)

        ax = axes[r, 3]
        fits = [fit_rune(RUNES[i], tpn, ypn) for i in np.argsort(-probs)[:5]]
        best = min(fits, key=lambda f: loo_rmse(f, tpn, ypn))
        tn = t / w
        ytrue = (y - lo) / sc
        pred = best(tn)
        rng_n = max(np.ptp(ytrue), 1e-12)
        ins, outs = tn <= 1.0, tn > 1.0
        e_in = np.sqrt(np.mean((pred[ins] - ytrue[ins]) ** 2)) / rng_n
        e_out = np.sqrt(np.mean((pred[outs] - ytrue[outs]) ** 2)) / rng_n
        ax.axvspan(0, 1, color="#efefef", lw=0)
        ax.plot(tn, ytrue, color=INK2, lw=1.5, ls="--", label="true trajectory")
        ax.plot(tn, pred, color=AQUA, lw=2, label=f"fitted {rune_key(best.rune)}")
        ax.plot(tpn, ypn, "o", color=INK, ms=3)
        ax.set_ylim(ytrue.min() - 0.15 * rng_n, ytrue.max() + 0.15 * rng_n)
        ax.set_yticks([])
        ax.set_title(f"4. fit its parameters → equation\nNRMSE seen {e_in:.1%} · predicted {e_out:.1%}", loc="left",
                     fontsize=9, color=INK)
        ax.text(0.5, ax.get_ylim()[0], "observed", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.text(1 + 0.5 * (tn.max() - 1), ax.get_ylim()[0], "predicted", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    top = max(float(h.max()) for *_, h in heat_rows) or 1.0  # one shared scale: quiet looks quiet
    for ax, tt, h in heat_rows:
        hh = np.maximum(0.38 * h / top, 0.004)
        ax.fill_between(tt, -0.5 - hh, -0.5 + hh, color=INK, lw=0)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    p = out / "pipeline_end_to_end.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_scores(e2e: str, out: Path) -> Path:
    """Inside the interval, split by whether any rune can draw f at all."""
    rows = json.load(open(e2e))
    rs = [r["w1.0"] for r in rows if r.get("src") == "odebench" and isinstance(r.get("w1.0"), dict) and "spline" in r["w1.0"]]
    ins = [x for x in rs if x["oracle best of 24 (diagnostic)"]["interp"] < 0.02]
    outs = [x for x in rs if x["oracle best of 24 (diagnostic)"]["interp"] >= 0.02]
    meths = [("reader composite loo", "retrofit (reader → fit, LOO)", BLUE), ("reader@3", "retrofit (reader top-3, BIC)", "#84b9f3"),
             ("spline", "spline through the dots", "#bbbbbb")]
    groups = [("all", rs), ("rune can draw f", ins), ("no rune can draw f", outs)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, stat, ttl in ((axs[0], "share", "trajectories matched within 5% everywhere in the interval"),
                          (axs[1], "median", "median error over the whole interval (NRMSE, lower = better)")):
        for gi, (gname, grp) in enumerate(groups):
            for mi, (m, _, col) in enumerate(meths):
                v = np.asarray([x[m]["interp"] for x in grp])
                val = float(np.mean(v < 0.05)) if stat == "share" else float(np.median(v))
                x = gi + (mi - 1) * 0.26
                ax.bar(x, val, width=0.24, color=col)
                ax.text(x, val * (1.02 if stat == "share" else 1.15), f"{val:.0%}" if stat == "share" else f"{val:.2%}",
                        ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(3), [f"{g}\n(n={len(grp)})" for g, grp in groups], fontsize=9)
        ax.set_title(ttl, fontsize=10, loc="left", color=INK)
        if stat == "median":
            ax.set_yscale("log")
            ax.set_ylim(5e-5, 1)
        else:
            ax.set_ylim(0, 1.1)
    axs[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in meths], labels=[l for _, l, _ in meths],
                  fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"ODEBench, {len(rs)} trajectories, 15 exact dots, graded on a dense grid against the true f (no answer key)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    p = out / "odebench_scoreboard.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--e2e", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(fig_pipeline(a.ckpt, a.width, a.out))
    if a.e2e:
        print(fig_scores(a.e2e, a.out))
