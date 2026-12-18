"""GIF exporter rendering Hadron's single-organism dot-by-dot evolution lineage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from hadron.neat import OrganismGenome
from hadron.spine import grow_spine


def render_evolution_gif(
    replay_path: Path,
    out_gif: Path,
    *,
    case_id: str = "unseen_peak",
    fps: int = 12,
    dpi: int = 110,
) -> Path:
    """Render a real-time dot-by-dot GIF of ONE single organism evolving across generations."""
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in data["cases"]}
    cs = cases.get(case_id, data["cases"][0])
    tau = np.asarray(cs["tau"], dtype=np.float64)
    yn = np.asarray(cs["yn"], dtype=np.float64)

    # Pick up to 8 key milestone generations showing progression from early death to survival
    lineage = data["lineage"]
    if len(lineage) > 8:
        idxs = np.unique(np.round(np.linspace(0, len(lineage) - 1, 8)).astype(int))
        chosen = [lineage[int(i)] for i in idxs]
    else:
        chosen = lineage

    # Build step-by-step dot-by-dot animation frames (one frame per dot step + pause on death/win)
    anim_frames: list[dict] = []
    for entry in chosen:
        org = OrganismGenome.from_dict(entry["brain"])
        s_fn, i_fn = org.compile()
        sp = grow_spine(tau, yn, s_fn, i_fn, record_frames=True)
        for fr in sp.frames:
            anim_frames.append({"entry": entry, "frame": fr, "sp": sp})
        # Hold final state of this generation for 4 frames so viewer sees death or finish
        if sp.frames:
            for _ in range(4):
                anim_frames.append({"entry": entry, "frame": sp.frames[-1], "sp": sp})

    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="#090e1a")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.12)

    def draw_frame(idx: int) -> None:
        item = anim_frames[idx]
        entry = item["entry"]
        fr = item["frame"]
        head_t = fr.step_idx

        ax.clear()
        ax.set_facecolor("#0d1424")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.20, 1.20)
        ax.axhspan(-0.25, 0.0, color="#ef4444", alpha=0.12)
        ax.axhline(0.0, color="#ef4444", ls="--", lw=1.2, alpha=0.85)
        ax.grid(color="#334155", alpha=0.25, lw=0.6)
        for sp_name in ("top", "right"):
            ax.spines[sp_name].set_visible(False)
        for sp_name in ("left", "bottom"):
            ax.spines[sp_name].set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=9)

        status = "REACHED" if fr.reached else f"DIED ({fr.died_reason})"
        ax.set_title(
            f"HADRON SINGLE ORGANISM | Gen {entry['gen']:3d} ({entry['hidden']} hidden) | "
            f"Target P{head_t}/{len(tau) - 1} — {status}",
            color="#f1f5f9",
            fontsize=10.5,
            fontfamily="monospace",
            pad=10,
        )

        # Unseen future veil beyond head_t
        if head_t < len(tau) - 1:
            ax.axvspan(float(tau[head_t]) + 0.015, 1.03, color="#020617", alpha=0.65, zorder=2)

        # 1D Reference line vector T_k
        k = head_t - 1
        ax.annotate(
            "",
            xy=(tau[k + 1], yn[k + 1]),
            xytext=(tau[k], yn[k]),
            arrowprops={"arrowstyle": "->", "color": "#fbbf24", "lw": 1.6, "alpha": 0.6},
            zorder=3,
        )

        # Grown tail spans (cyan) + active head span (gold or red if died)
        for j in range(len(fr.span_xs) - 1):
            ax.plot(fr.span_xs[j], fr.span_ys[j], color="#38bdf8", lw=2.5, zorder=4)
        act_col = "#fbbf24" if fr.reached else "#ef4444"
        ax.plot(fr.span_xs[-1], fr.span_ys[-1], color=act_col, lw=2.8, zorder=5)

        if fr.death_pt is not None and not fr.reached:
            ax.scatter(
                [fr.death_pt[0]],
                [fr.death_pt[1]],
                marker="x",
                s=80,
                color="#ef4444",
                lw=2.5,
                zorder=7,
            )

        # Visible dots up to head_t; dimmed future dots behind veil
        for i in range(len(tau)):
            seen = i <= head_t
            is_h = i < len(fr.hinged) and fr.hinged[i]
            marker = "D" if is_h else "o"
            col = "#f97316" if is_h else ("#fbbf24" if i == head_t else "#f8fafc")
            ax.scatter(
                [tau[i]],
                [yn[i]],
                s=44 if i == head_t else 28,
                marker=marker,
                color=col,
                alpha=1.0 if seen else 0.22,
                edgecolors="#090e1a",
                lw=0.8,
                zorder=6,
            )

    anim = FuncAnimation(fig, draw_frame, frames=len(anim_frames), repeat=True)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_gif), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out_gif


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Path to evolution_replay.json")
    parser.add_argument("--case", type=str, default="unseen_peak", help="Gauntlet case id.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/hadron_cpu/evolution.gif"))
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args(argv)
    path = render_evolution_gif(args.replay, args.out, case_id=args.case, fps=args.fps)
    print(f"Rendered dot-by-dot GIF -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
