"""Where the synthetic pipeline stands: random Rune(y, x, m, osc) -> curve -> exact dots ->
dreptele -> string -> ride -> heat strip + bend boxes, one row per sample.

Uses the same rune grammar as the human battery (``eval.human_battery.rune_spec``), so what the
learned reader trains on is what the labellers see.

Run:  uv run python -m eval.pipeline_gallery --out DIR [--n 12] [--seed 7]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval.human_battery import OBJECTS, T_DENSE, make_one, mixed_spec, obj_key, rune_spec  # noqa: E402

BLUE, RED = "#1f77b4", "#d62728"
_W_REF = 8.0  # stroke width that fills the strip; typical sharp bend ~4-8, logit steps go past


def _partition(ax, windows, x_of=lambda v: v) -> None:  # noqa: ANN001
    ax.axvspan(0, 1, color=RED, alpha=0.12, lw=0)
    for a, b in windows:
        ax.axvspan(x_of(a), x_of(b), color="white", lw=0)
        ax.axvspan(x_of(a), x_of(b), color=BLUE, alpha=0.22, lw=0)


def render(out: Path, n: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    picks = [OBJECTS[i] for i in rng.choice(len(OBJECTS), size=n - 2, replace=False)] + ["mixed"] * 2
    fig, axes = plt.subplots(n, 3, figsize=(16, 2.6 * n), gridspec_kw={"width_ratios": [1.1, 1, 1.3]})
    for r, obj in enumerate(picks):
        if obj == "mixed":
            spec, t_pins, _, (curve, _, truth), _ = make_one(rng, lambda k: mixed_spec(rng, k), (12, 25))
            name = "mixed composition"
        else:
            y, x, m, osc = obj
            spec, t_pins, _, (curve, _, truth), _ = make_one(
                rng, lambda k, y=y, x=x, m=m, osc=osc: rune_spec(rng, y, x, m, osc, k), (8, 25)
            )
            name = f"Rune(y={y}, x={x}, m={m}, osc={osc})  [{obj_key(y, x, m, osc)}]"
        ride = curve.ride
        L = float(ride.distance[-1]) or 1.0

        ax = axes[r, 0]
        _partition(ax, ride.hot_windows())
        ax.plot(T_DENSE, truth, color="#999", lw=1, ls="--", label="truth")
        ax.plot(curve.trace.tau, curve.trace.u_mean, color="#e07b39", lw=0.9, label="dreptele")
        ax.plot(curve.trace.tau, curve.trace.u_mean, "o", color="#666", ms=3, label="dots")
        ax.plot(curve.time, curve.height, color="black", lw=1.5, label="string")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_title(f"{name}, {t_pins.size} dots", fontsize=9, loc="left")
        if r == 0:
            ax.legend(fontsize=7, loc="best")

        ax = axes[r, 1]
        prog = ride.progress
        ax.plot(prog, ride.coaster_speed, lw=1, label="coaster speed")
        ax.plot(prog, np.abs(ride.bend) * ride.coaster_speed, lw=1, label="turn rate")
        ax.plot(prog, np.sqrt(ride.cabin_energy), lw=1.2, label="cabin swing")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xlim(0, 1)
        ax.set_title("ride on s/L", fontsize=9, loc="left")
        if r == 0:
            ax.legend(fontsize=7, ncol=3, loc="upper right")

        ax = axes[r, 2]
        _partition(ax, [(a / L, b / L) for a, b in ride.hot_segments()])
        # One shared scale for every row (not each row's own max): quiet curves must LOOK quiet.
        w = np.arcsinh(ride.stroke_width)
        half = np.clip(0.5 * w / np.arcsinh(_W_REF), 0.006, 0.5)
        ax.fill_between(prog, -half, half, color="black", lw=0)
        ax.set_ylim(-0.55, 0.55)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_title("heat strip (width, shared scale) + bend boxes (blue)", fontsize=9, loc="left")
    axes[-1, 0].set_xlabel("normalized time")
    axes[-1, 1].set_xlabel("s / L")
    axes[-1, 2].set_xlabel("s / L")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"pipeline_seed{seed}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(render(a.out, a.n, a.seed))


if __name__ == "__main__":
    main()
