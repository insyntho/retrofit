"""Show where the evidence for a Type lives and the box that covers it (evidence log E-006).

Top: dots, true curve, the generator's box (grey dashes) and the evidence box (green).
Bottom: for each rival, |true curve - rival's best fit| in noise units. Where those curves
rise above ~1-2 at the dots is where a box must reach to separate the Type from that rival.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from retrofit.curve import CurveConfig
from retrofit.generator import (
    CONFUSABLE_NEIGHBORS,
    VALID_SHAPE_TYPES,
    GeneratorConfig,
    TypeGenerator,
)
from retrofit.generator import ShapeType as S
from retrofit.labeler import observations
from retrofit.labeler.evidence import evidence_box, rival_deviation

out_path = sys.argv[1] if len(sys.argv) > 1 else "out/evidence_boxes.png"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
show = (S.PULSE, S.MICHAELIS_MENTEN, S.BIEXPONENTIAL, S.EXPONENTIAL)

# Replay the same draw order as plot_generator_boxes.py so the samples match.
cfg = GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))
rng = np.random.default_rng(seed)
samples = {t: TypeGenerator(t, config=cfg).sample_positive(rng) for t in VALID_SHAPE_TYPES}

fig, axes = plt.subplots(
    2, len(show), figsize=(5.0 * len(show), 8.0), gridspec_kw={"height_ratios": [2.2, 1.2]}
)
rival_colors = ("#7b3294", "#e66101", "#0571b0")
for col, t in enumerate(show):
    s = samples[t]
    tau, u = observations(s.trace)
    dots = np.unique(tau)
    sig = s.truth.noise
    best, _ = evidence_box(s.truth.time, s.truth.height, dots, t, noise=sig)
    ax, ax2 = axes[0, col], axes[1, col]

    ax.plot(s.truth.time, s.truth.height, color="0.55", ls="--", lw=1.2, label="truth")
    ax.scatter(tau, u, s=16, color="k", zorder=3, label="dots")
    g = s.target_box
    ax.add_patch(
        Rectangle(
            (g.time_start, -0.02),
            g.time_end - g.time_start,
            1.06,
            fill=False,
            edgecolor="0.35",
            lw=1.8,
            ls="--",
            label="generator box",
        )
    )
    if best is not None:
        ax.add_patch(
            Rectangle(
                (best.tau_start, -0.02),
                best.width,
                1.06,
                color="#1a9850",
                alpha=0.18,
                lw=0,
                label="evidence box",
            )
        )
        ax.add_patch(
            Rectangle(
                (best.tau_start, -0.02),
                best.width,
                1.06,
                fill=False,
                edgecolor="#1a9850",
                lw=2.2,
            )
        )
        per = ", ".join(f"{r.value} {m:+.0f}" for r, m in best.margins.items())
        verdict = f"evidence box: {best.n_obs} dots, expected margins\n{per}"
    else:
        verdict = "no window reaches the margin:\nthe dots cannot separate it from a rival"
    ax.set_title(f"{t.value} ({s.truth.variant})\n{verdict}", fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.05, 1.08)
    ax.tick_params(labelsize=7)
    if col == 0:
        ax.legend(fontsize=8, loc="upper right")

    for r, c in zip(CONFUSABLE_NEIGHBORS[t], rival_colors, strict=True):
        dev = rival_deviation(s.truth.time, s.truth.height, r)
        z = np.abs(dev) / sig
        ax2.plot(s.truth.time, z, color=c, lw=1.5, label=f"vs {r.value}")
        ax2.scatter(dots, np.interp(dots, s.truth.time, z), color=c, s=10, zorder=3)
    ax2.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_xlabel("time (normalized)", fontsize=8)
    if col == 0:
        ax2.set_ylabel("|truth - best rival| / noise", fontsize=8)
    ax2.legend(fontsize=7, loc="upper right")
    ax2.tick_params(labelsize=7)

fig.suptitle(
    "Where the evidence lives: rival deviation (bottom) decides the box (top), no shape rules",
    fontsize=12,
)
fig.tight_layout()
fig.savefig(out_path, dpi=110)
print(out_path)
