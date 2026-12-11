"""Run the pipeline on real PK series and judge the GEOMETRIC fit.

Datasets (R, via Rdatasets CSV mirror, copied to data/real/):
  Theoph        oral theophylline, 12 subjects (datasets::Theoph)
  Indometh      IV indometacin, 6 subjects (datasets::Indometh)
  Remifentanil  infusion then washout, 65 subjects (nlme::Remifentanil)

Geometric scores per series: trace gap (fitted shape's own T2L trace vs the rail's trace,
RMS over channels, each scaled by the rail's peak), word gap (edit distance between the
literal words, normalised), rail gap (RMS distance between fitted shape and rail in the unit box).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.flow.stage.symbolic.preprocess import from_arrays  # noqa: E402
from src.pipeline.run import run  # noqa: E402

DATA = ROOT / "data" / "real"
SETS = {
    "Theoph": ("Subject", "Time", "conc"),
    "Indometh": ("Subject", "time", "conc"),
    "Remifentanil": ("Subject", "Time", "conc"),
}


def series(name):
    sub, tc, vc = SETS[name]
    rows = list(csv.DictReader((DATA / f"{name}.csv").open()))
    by = defaultdict(list)
    for r in rows:
        try:
            by[r[sub]].append((float(r[tc]), float(r[vc])))
        except ValueError:
            continue
    for s in sorted(by, key=lambda k: int(k)):
        t, y = zip(*by[s], strict=False)
        yield from_arrays(t, y, f"{name}-S{s}", ("time", "conc"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/eval_real")
    ap.add_argument("--per-set", type=int, default=0, help="0 = all subjects")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rows, shown = [], defaultdict(list)
    for name in SETS:
        for i, sr in enumerate(series(name)):
            if a.per_set and i >= a.per_set:
                break
            r = run(sr, out / name / sr.name)
            s = r["summary"]
            rows.append(
                dict(
                    dataset=name,
                    **{
                        k: s[k]
                        for k in (
                            "name",
                            "n_dots",
                            "word",
                            "tree",
                            "form",
                            "trace_gap",
                            "rail_gap",
                            "candidate_word",
                        )
                    },
                )
            )
            if len(shown[name]) < 6:
                shown[name].append(r)
            print(
                f"{s['name']:18s} {s['n_dots']:3d} dots  [{s['word']}] -> {s['tree']:22s} {s['form']:5s} "
                f"trace gap {s['trace_gap']:.3f}  rail gap {s['rail_gap']:.3f}"
            )
    (out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    overview(shown, out / "real_overview.png")
    lines = [
        "| dataset | n | trees chosen | ODE / switch / PCLIP | median trace gap | median rail gap |",
        "|---|---|---|---|---|---|",
    ]
    for name in SETS:
        R = [r for r in rows if r["dataset"] == name]
        trees = ", ".join(f"{k} ×{v}" for k, v in Counter(r["tree"] for r in R).most_common())
        lines.append(
            f"| {name} | {len(R)} | {trees} | {'/'.join(str(sum(r['form'] == k for r in R)) for k in ('ode', 'switch', 'pclip'))} | "
            f"{np.median([r['trace_gap'] for r in R]):.3f} | {np.median([r['rail_gap'] for r in R]):.3f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def overview(shown, path):
    names = list(shown)
    fig, axes = plt.subplots(len(names), 6, figsize=(22, 3.4 * len(names)), dpi=130)
    tn = np.linspace(0, 1, 600)
    for i, name in enumerate(names):
        for j in range(6):
            ax = axes[i, j]
            if j >= len(shown[name]):
                ax.axis("off")
                continue
            r = shown[name][j]
            sr, rail, ch = r["series"], r["rail"], r["choice"]
            ax.plot(sr.t, sr.y, "--", color="#8a93a6", lw=0.9)
            ax.plot(sr.to_t(tn), sr.to_y(rail.spline(tn)), color="#d62828", lw=2.2)
            ax.plot(sr.to_t(tn), sr.to_y(ch.best.fit(tn)), color="#6a1b9a", lw=1.4, ls=(0, (4, 2)))
            ax.plot(sr.t, sr.y, "o", ms=4, mfc="white", mec="#1d2433", mew=1.1)
            ax.set_title(
                f"{sr.name}\n{ch.best.candidate.template.tree}  ({ch.kind.upper()})  gap {ch.best.trace_gap:.2f}",
                fontsize=9.5,
            )
            ax.tick_params(labelsize=7)
    fig.suptitle(
        "Real PK series: rail (red) vs Stage I shape inflated by Stage II (purple dashed)",
        fontsize=15,
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
