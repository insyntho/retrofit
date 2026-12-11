"""Friends' red/blue labels vs the T2L active zones and the Stage I reader.

Each label file (frozen labeller app, format human-battery-label v3) holds the dots,
the generating curve and the labeller's marks: blue = bend, red = straight, over normalised time.
For every file we run the symbolic stage on the dots only and compare, on a 400-point time grid:
  human blue    vs  T2L active zones (before calibration: activity above its mean)
  human blue    vs  reader bend (letter != ε)
  human blue    vs  truth bend (letters of the generating curve)
Then the humans calibrate one knob, the activity level that opens a zone (fit on one labeller,
tested on the others). That level is what lib.t2l.ZONE_LEVEL now ships with.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lib.grammar import letters  # noqa: E402
from lib.rail import FRAME_W  # noqa: E402
from lib.t2l import active_zones, runs  # noqa: E402
from src.flow.stage.symbolic import inference, model  # noqa: E402
from src.flow.stage.symbolic.preprocess import from_arrays  # noqa: E402

TG = np.linspace(0, 1, 400)
LEVELS = np.round(np.arange(0.30, 0.91, 0.05), 2)


def human_mask(d):
    m = np.zeros_like(TG, bool)
    for seg in d["marks"]["segments"]:
        if seg["color"] == "blue":
            m |= (TG >= seg["t0"]) & (TG <= seg["t1"])
    return m


def truth_mask(d, y_span):
    t = np.asarray(d["true_curve"]["t"], float)
    y = np.asarray(d["true_curve"]["y"], float)
    (d1,) = [np.gradient(y, t)]
    d2 = np.gradient(d1, t)
    sx, sy = FRAME_W / (t[-1] - t[0]), 1.0 / y_span
    g1 = d1 * sy / sx
    kap = d2 * sy / sx**2 / (1 + g1**2) ** 1.5
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(t) * sx, np.diff(y) * sy))])
    return np.interp(TG, t, (letters(d1, kap, s) > 0).astype(float)) > 0.5


def zone_mask(rail, sr, zones):
    m = np.zeros_like(TG, bool)
    for a, b in zones:
        ta, tb = sr.to_t(np.interp([a, b], rail.s, rail.t_of_s))
        m |= (TG >= ta) & (TG <= tb)
    return m


def reader_mask(rail, sr, reading):
    bend = (reading.letter_p.argmax(0) > 0).astype(float)
    tt = sr.to_t(np.interp(reading.grid, rail.s, rail.t_of_s))
    return np.interp(TG, tt, bend) > 0.5


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def agree(a, b):
    return float((a == b).mean())


def turning_share(rail, sr, mask):
    tt = sr.to_t(rail.t_of_s)
    inside = np.interp(tt, TG, mask.astype(float)) > 0.5
    w = np.abs(rail.kappa)
    return float(w[inside].sum() / max(w.sum(), 1e-12)), float(mask.mean())


def load(dirs):
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            j = json.loads(f.read_text())
            if j.get("format") == "human-battery-label":
                yield j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="/mnt/project-files/human-battery/labels")
    ap.add_argument("--out", default="out/eval_human")
    ap.add_argument("--fit-on", default="Csa")
    ap.add_argument("--checkpoint")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [p for p in Path(a.labels).iterdir() if p.is_dir() and p.name != "review"]
    recs, examples = [], []
    for d in load(dirs):
        dots = np.asarray(d["dots"], float)
        sr = from_arrays(dots[:, 0], dots[:, 1], d["curve_id"])
        rail = model.build(sr)
        tr = inference.t2l(rail)
        rd = inference.read(tr, a.checkpoint)
        H = human_mask(d)
        Tm = truth_mask(d, np.ptp(dots[:, 1]))
        Zm = zone_mask(rail, sr, active_zones(tr, level="mean"))
        Rm = reader_mask(rail, sr, rd)
        Zl = {lv: zone_mask(rail, sr, active_zones(tr, level=lv)) for lv in LEVELS}
        share, tshare = turning_share(rail, sr, H)
        recs.append(
            dict(
                labeler=d["labeler"].lower(),
                seed=d["seed"],
                curve=d["curve_id"],
                cal=d["calibration"],
                obj=d["truth"]["object"],
                H=H,
                T=Tm,
                Z=Zm,
                R=Rm,
                Zl=Zl,
                share=share,
                tshare=tshare,
            )
        )
        if len(examples) < 8 and d["labeler"].lower() == "csa" and not d["calibration"]:
            examples.append((d, sr, rail, rd, H, Tm, Zm, Rm))
    report = summarise(recs, a.fit_on.lower())
    (out / "human_vs_t2l.json").write_text(json.dumps(report, indent=2))
    sheet(examples, out / "human_vs_t2l_examples.png")
    bars(report, out / "human_vs_t2l.png")
    print(json.dumps(report, indent=2))


def summarise(recs, fit_on):
    by = defaultdict(list)
    for r in recs:
        by[r["labeler"]].append(r)
    rep = {"n_labels": len(recs), "labelers": {k: len(v) for k, v in by.items()}, "per_labeler": {}}
    for k, R in by.items():
        rep["per_labeler"][k] = {
            "human~truth IoU": np.mean([iou(r["H"], r["T"]) for r in R]),
            "human~T2L zones IoU": np.mean([iou(r["H"], r["Z"]) for r in R]),
            "human~reader IoU": np.mean([iou(r["H"], r["R"]) for r in R]),
            "reader~truth IoU": np.mean([iou(r["R"], r["T"]) for r in R]),
            "T2L zones~truth IoU": np.mean([iou(r["Z"], r["T"]) for r in R]),
            "human~T2L agreement": np.mean([agree(r["H"], r["Z"]) for r in R]),
            "turning inside blue": float(np.median([r["share"] for r in R])),
            "time inside blue": float(np.median([r["tshare"] for r in R])),
        }
    cal = defaultdict(list)
    for r in recs:
        if r["cal"]:
            cal[r["seed"]].append(r)
    pairs = [
        iou(x["H"], y["H"])
        for g in cal.values()
        for i, x in enumerate(g)
        for y in g[i + 1 :]
        if x["labeler"] != y["labeler"]
    ]
    rep["inter-rater IoU (shared calibration curves)"] = float(np.mean(pairs)) if pairs else None
    rep["inter-rater pairs"] = len(pairs)
    train = [r for r in recs if r["labeler"] == fit_on]
    test = [r for r in recs if r["labeler"] != fit_on]
    score = {lv: np.mean([iou(r["H"], r["Zl"][lv]) for r in train]) for lv in LEVELS}
    best = max(score, key=score.get)
    rep["calibration"] = {
        "fit on": fit_on,
        "test on": sorted({r["labeler"] for r in test}),
        "opening level (activity quantile) chosen by humans": float(best),
        "test IoU, default (activity above mean)": float(
            np.mean([iou(r["H"], r["Z"]) for r in test])
        ),
        "test IoU, human-calibrated": float(np.mean([iou(r["H"], r["Zl"][best]) for r in test])),
        "test truth IoU, default": float(np.mean([iou(r["T"], r["Z"]) for r in test])),
        "test truth IoU, human-calibrated": float(
            np.mean([iou(r["T"], r["Zl"][best]) for r in test])
        ),
    }
    return jsonable(rep)


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [jsonable(v) for v in o]
    if isinstance(o, np.floating | float):
        return round(float(o), 4)
    return o


def bars(rep, path):
    keys = [
        "human~truth IoU",
        "human~T2L zones IoU",
        "human~reader IoU",
        "T2L zones~truth IoU",
        "reader~truth IoU",
    ]
    labs = list(rep["per_labeler"])
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
    w = 0.8 / len(labs)
    cols = ["#4c9be8", "#f28e2b", "#59a14f", "#e15759"]
    for i, L in enumerate(labs):
        v = [rep["per_labeler"][L][k] for k in keys]
        ax.bar(
            np.arange(len(keys)) + i * w - 0.4 + w / 2,
            v,
            w,
            label=f"{L} ({rep['labelers'][L]})",
            color=cols[i % 4],
        )
    ir = rep["inter-rater IoU (shared calibration curves)"]
    if ir:
        ax.axhline(ir, color="#1d2433", ls="--", lw=1, label=f"human vs human {ir:.2f}")
    ax.set_xticks(range(len(keys)), [k.replace(" IoU", "") for k in keys], fontsize=9)
    ax.set_ylabel("IoU of bend zones (time axis)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8.5, ncol=3)
    c = rep["calibration"]
    ax.set_title(
        "Human bend marks vs T2L zones (mean rule) and Stage I reader.  Zone level calibrated on Csa "
        f"({c['opening level (activity quantile) chosen by humans']:.2f}), tested on Ioan+Bjorn: "
        f"zones~truth {c['test truth IoU, default']:.2f} → {c['test truth IoU, human-calibrated']:.2f}, "
        f"zones~human {c['test IoU, default (activity above mean)']:.2f} → {c['test IoU, human-calibrated']:.2f}",
        fontsize=9.5,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def sheet(examples, path):
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.3 * len(examples)), dpi=140)
    tn = np.linspace(0, 1, 600)
    for ax, (d, sr, rail, rd, H, Tm, Zm, Rm) in zip(np.atleast_1d(axes), examples, strict=False):
        ax.plot(sr.to_t(tn), sr.to_y(rail.spline(tn)), color="#d62828", lw=2)
        ax.plot(sr.t, sr.y, "o", ms=3.5, mfc="white", mec="#1d2433")
        for row, (m, col, lab) in enumerate(
            [
                (H, "#1f77d4", "human"),
                (Zm, "#ffb347", "T2L"),
                (Rm, "#59a14f", "reader"),
                (Tm, "#8a93a6", "truth"),
            ]
        ):
            y0 = -0.12 - 0.1 * row
            for a, b in runs(m):
                ax.add_patch(plt.Rectangle((TG[a], y0), TG[b - 1] - TG[a], 0.07, color=col, lw=0))
            ax.text(-0.01, y0 + 0.035, lab, ha="right", va="center", fontsize=7)
        ax.set_ylim(-0.52, 1.08)
        ax.set_xlim(-0.08, 1.0)
        ax.set_yticks([])
        ax.set_title(
            f"{d['curve_id']} · {d['truth']['object']} · reader word {rd.word}",
            fontsize=8.5,
            loc="left",
        )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
