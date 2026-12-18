"""Optional GIF/MP4 exporter rendering the Hadron evolution replay as a shareable animation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def render_evolution_gif(
    replay_path: Path,
    out_gif: Path,
    *,
    fps: int = 4,
    dpi: int = 110,
) -> Path:
    """Render a 2x3 dark-mode Gauntlet evolution timelapse GIF from ``evolution_replay.json``."""
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    grid = data["grid"]
    cases = data["cases"]
    snaps = data["snapshots"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), facecolor="#090e1a")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.89, bottom=0.07, wspace=0.18, hspace=0.28)
    title_txt = fig.suptitle(
        "", color="#f1f5f9", fontsize=13, fontweight="bold", fontfamily="monospace"
    )

    def draw_frame(idx: int) -> None:
        snap = snaps[idx]
        title_txt.set_text(
            f"HADRON NEAT CAUSAL FK/IK  |  Gen {snap['gen']:3d}  |  "
            f"Val Fit {snap['best_fit']:+.4f}  |  Species {snap['n_species']}  |  "
            f"Hidden Neurons {snap['champ_hidden']} ({snap['champ_conns']} synapses)"
        )
        for ax, cs in zip(axes.flat, cases, strict=True):
            ax.clear()
            ax.set_facecolor("#0d1424")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.22, 1.20)
            ax.axhspan(-0.25, 0.0, color="#ef4444", alpha=0.12)
            ax.axhline(0.0, color="#ef4444", ls="--", lw=1.0, alpha=0.85)
            ax.grid(color="#334155", alpha=0.25, lw=0.6)
            for sp_name in ("top", "right"):
                ax.spines[sp_name].set_visible(False)
            for sp_name in ("left", "bottom"):
                ax.spines[sp_name].set_color("#334155")
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.set_title(cs["title"], color="#e2e8f0", fontsize=10, pad=5)

            c_snap = snap["curves"][cs["id"]]
            if cs["y_true"] is not None:
                ax.plot(grid, cs["y_true"], color="#cbd5e1", ls=":", lw=1.1, alpha=0.55)
            ax.plot(grid, cs["baselines"]["cubic"], color="#f43f5e", ls="--", lw=1.0, alpha=0.55)
            ax.fill_between(grid, c_snap["lower"], c_snap["upper"], color="#38bdf8", alpha=0.18)

            for org in c_snap["swarm"][1:]:
                col = "#ef4444" if org["crashed"] else "#38bdf8"
                ax.plot(grid, org["y"], color=col, lw=0.75, alpha=0.22)

            ax.plot(grid, c_snap["consensus"], color="#38bdf8", lw=2.3)
            ax.plot(grid, c_snap["champ_y"], color="#fbbf24", ls="--", lw=1.1, alpha=0.9)

            if cs["hidden_tau"]:
                ax.scatter(
                    cs["hidden_tau"],
                    cs["hidden_y"],
                    s=40,
                    facecolors="none",
                    edgecolors="#fbbf24",
                    linewidths=1.5,
                    zorder=5,
                )
            ax.scatter(
                cs["tau"],
                cs["yn"],
                s=24,
                color="#f8fafc",
                edgecolors="#090e1a",
                lw=0.8,
                zorder=6,
            )

    anim = FuncAnimation(fig, draw_frame, frames=len(snaps), repeat=True)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_gif), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out_gif


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Path to evolution_replay.json")
    parser.add_argument("--out", type=Path, default=Path("artifacts/hadron_cpu/evolution.gif"))
    parser.add_argument("--fps", type=int, default=4)
    args = parser.parse_args(argv)
    path = render_evolution_gif(args.replay, args.out, fps=args.fps)
    print(f"Rendered GIF -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
