"""Plot one generator positive per frontier Rune with its ideal box and labeler verdict."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from lib.curve import CurveConfig
from src.gen import GeneratorConfig, RuneGenerator, frontier_runes
from src.gen.labeler import label_window, observations

out_path = sys.argv[1] if len(sys.argv) > 1 else "out/generator_boxes.png"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
cfg = GeneratorConfig(curve_config=CurveConfig())
rng = np.random.default_rng(seed)
colors = {"rune": "#1a9850", "underdetermined": "#e08a00", "invalid": "#d73027"}

fig, axes = plt.subplots(3, 4, figsize=(17, 11.5))
for ax, r in zip(axes.flat, frontier_runes(), strict=False):
    s = RuneGenerator(r, config=cfg).sample_positive(rng)
    tau, u = observations(s.trace)
    b = s.target_box
    w = label_window(tau, u, r, b.time_start, b.time_end, noise=s.truth.noise)
    col = colors[w.label.value]

    ax.plot(s.truth.time, s.truth.height, color="0.6", lw=1.2, ls="--", label="truth")
    ax.plot(s.curve.time, s.curve.height, color="#3366aa", lw=1.6, label="pen path")
    ax.scatter(tau, u, s=16, color="k", zorder=3, label="raw dots")
    pad = 0.02
    ax.add_patch(
        Rectangle(
            (b.time_start, b.height_min - pad),
            b.time_end - b.time_start,
            b.height_max - b.height_min + 2 * pad,
            fill=True,
            alpha=0.15,
            color=col,
            lw=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (b.time_start, b.height_min - pad),
            b.time_end - b.time_start,
            b.height_max - b.height_min + 2 * pad,
            fill=False,
            edgecolor=col,
            lw=2,
        )
    )
    if b.landmark_time is not None:
        ax.axvline(b.landmark_time, color=col, lw=1, ls=":")
    rival = min(w.fits[1:], key=lambda f: f.aicc).rune.key if len(w.fits) > 1 else "-"
    margin = f"{w.margin:+.1f}" if np.isfinite(w.margin) else "n/a"
    ax.set_title(
        f"{r.key} ({s.truth.variant})\n"
        f"labeler: {w.label.value.upper()} [{w.reason}] dots={w.n_obs}\n"
        f"best rival {rival}, AICc margin {margin}",
        fontsize=9,
        color=col,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.tick_params(labelsize=7)

for ax in axes.flat[len(frontier_runes()) : -1]:
    ax.axis("off")

leg = axes.flat[-1]
leg.axis("off")
h, lab = axes.flat[0].get_legend_handles_labels()
h += [Rectangle((0, 0), 1, 1, fill=False, edgecolor=c, lw=2) for c in colors.values()]
lab += [f"generator box -> labeler says {k}" for k in colors]
leg.legend(h, lab, loc="center", fontsize=10, frameon=False)
fig.suptitle(
    f"Generator ideal boxes (one positive per Rune, seed {seed}); box colour = computed verdict",
    fontsize=13,
)
fig.tight_layout()
fig.savefig(out_path, dpi=110)
print(out_path)
