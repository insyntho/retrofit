"""GIF exporter rendering Hadron's continuous Two-Story Symbolic ODE morphogenesis."""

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
    case_id: str = "damped_wave",
    fps: int = 5,
    dpi: int = 110,
) -> Path:
    """Render a dark-mode GIF of ONE continuous symbolic ODE morphing through Story 1 & Story 2."""
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in data["cases"]}
    cs = cases.get(case_id, data["cases"][0])
    tau = cs["tau"]
    yn = cs["yn"]
    frames = cs["frames"]

    # Hold final converged frame slightly longer
    seq = list(frames) + ([frames[-1]] * 6 if frames else [])

    fig, ax = plt.subplots(figsize=(8.4, 5.0), facecolor="#090e1a")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.12)

    def draw_frame(idx: int) -> None:
        fr = seq[idx]
        head_k = fr["k"]
        ax.clear()
        ax.set_facecolor("#0d1424")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.18, 1.20)
        ax.axhspan(-0.22, 0.0, color="#ef4444", alpha=0.12)
        ax.axhline(0.0, color="#ef4444", ls="--", lw=1.2, alpha=0.85)
        ax.grid(color="#334155", alpha=0.25, lw=0.6)
        for sp_name in ("top", "right"):
            ax.spines[sp_name].set_visible(False)
        for sp_name in ("left", "bottom"):
            ax.spines[sp_name].set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=9)

        st_lbl = (
            "STORY 1 (Causal Dot-by-Dot)"
            if fr["story"] == 1
            else "STORY 2 (Whole-Curve Polish)"
        )
        ax.set_title(
            f"{cs['title']} | {st_lbl} | Gen {fr['gen']} | {fr['sym']}\n"
            f"{fr['note']}",
            color="#f1f5f9",
            fontsize=9.5,
            fontfamily="monospace",
            pad=8,
        )

        # Unseen future veil during Story 1
        if fr["story"] == 1 and head_k < len(tau) - 1:
            ax.axvspan(float(tau[head_k]) + 0.015, 1.03, color="#020617", alpha=0.68, zorder=2)

        # 1D Reference Vector T_{k-1} during Story 1
        if fr["story"] == 1 and head_k >= 1:
            ax.annotate(
                "",
                xy=(tau[head_k], yn[head_k]),
                xytext=(tau[head_k - 1], yn[head_k - 1]),
                arrowprops={"arrowstyle": "->", "color": "#fbbf24", "lw": 1.6, "alpha": 0.65},
                zorder=3,
            )

        # Inertial overshoot ghost (car flying past the turn!)
        if fr["ots"]:
            ax.plot(fr["ots"], fr["oys"], color="#ef4444", ls="--", lw=1.6, alpha=0.55, zorder=4)

        # Living continuous symbolic ODE curve
        col = "#38bdf8" if fr["story"] == 1 else "#10b981"
        ax.plot(fr["ts"], fr["ys"], color=col, lw=2.8, zorder=5)

        # Revealed dots only
        for i in range(len(tau)):
            if fr["story"] == 1 and i > head_k:
                continue
            c_dot = "#fbbf24" if (fr["story"] == 1 and i == head_k) else "#f8fafc"
            ax.scatter(
                [tau[i]],
                [yn[i]],
                s=46 if c_dot == "#fbbf24" else 30,
                color=c_dot,
                edgecolors="#090e1a",
                lw=0.9,
                zorder=6,
            )

    anim = FuncAnimation(fig, draw_frame, frames=len(seq), repeat=True)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_gif), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out_gif


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Path to morph_replay.json")
    parser.add_argument("--case", type=str, default="damped_wave")
    parser.add_argument("--out", type=Path, default=Path("artifacts/hadron_v4/evolution.gif"))
    parser.add_argument("--fps", type=int, default=4)
    args = parser.parse_args(argv)
    path = render_evolution_gif(args.replay, args.out, case_id=args.case, fps=args.fps)
    print(f"Rendered GIF -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
