"""Strip gallery: string + ride channels + pulled-taut heat strip, per rune, at several params.

The point is to *look* before Phase 3 trains anything on the strip. Each row is one curve:

1. left: the pins (grey), the straight lines joining them (dreptele, orange), and the string
   smoothed from them (black), hot bursts shaded;
2. middle: the ride channels on s/L - felt jerk (tangential, normal) and the gondola's ringing
   amplitude riding forward and backward;
3. right: the pulled-taut strip. Stroke width = sqrt(heat), drawn as a band along s/L, so it
   reads like morse code. Width is on one shared absolute scale for the whole gallery
   (log-ish via asinh) so a cold curve really looks thin next to a hot one.

Run:  uv run python -m eval.strip_gallery --out gallery/            (clean pins)
      uv run python -m eval.strip_gallery --out gallery/ --noise 0.03  (noisy pins)
"""

import argparse
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lib import build_curve, build_trace  # noqa: E402

Fn = Callable[[np.ndarray], np.ndarray]


def _families() -> dict[str, list[tuple[str, Fn]]]:
    """Rune families at several parameter values, written on t in [0, 1]."""
    return {
        "01_line": [
            ("rising slope 0.5", lambda t: 0.2 + 0.5 * t),
            ("rising slope 3", lambda t: 0.1 + 3.0 * t),
            ("falling slope 1", lambda t: 1.2 - 1.0 * t),
        ],
        "02_exp_decay": [
            ("k = 2", lambda t: np.exp(-2.0 * t)),
            ("k = 6", lambda t: np.exp(-6.0 * t)),
            ("k = 20", lambda t: np.exp(-20.0 * t)),
        ],
        "03_logistic": [
            ("r = 8", lambda t: 1.0 / (1.0 + np.exp(-8.0 * (t - 0.5)))),
            ("r = 15", lambda t: 1.0 / (1.0 + np.exp(-15.0 * (t - 0.5)))),
            ("r = 40", lambda t: 1.0 / (1.0 + np.exp(-40.0 * (t - 0.4)))),
        ],
        "04_hill": [
            ("n = 1 (MM)", lambda t: t / (0.15 + t)),
            ("n = 2", lambda t: t**2 / (0.3**2 + t**2)),
            ("n = 6", lambda t: t**6 / (0.4**6 + t**6)),
        ],
        "05_parabola": [
            ("shallow, vertex 0.5", lambda t: 0.2 + 0.5 * (t - 0.5) ** 2),
            ("steep, vertex 0.5", lambda t: 0.05 + 4.0 * (t - 0.5) ** 2),
            ("steep, vertex 0.3", lambda t: 0.05 + 3.0 * (t - 0.3) ** 2),
        ],
        "06_pulse": [
            ("ka/ke = 3", lambda t: np.exp(-2.0 * t) - np.exp(-6.0 * t)),
            ("ka/ke = 10", lambda t: np.exp(-1.5 * t) - np.exp(-15.0 * t)),
            ("ka/ke = 40", lambda t: np.exp(-1.0 * t) - np.exp(-40.0 * t)),
        ],
        "07_biexp_decay": [
            ("fast 10 + slow 1", lambda t: 0.6 * np.exp(-10.0 * t) + 0.4 * np.exp(-1.0 * t)),
            ("fast 30 + slow 0.5", lambda t: 0.7 * np.exp(-30.0 * t) + 0.3 * np.exp(-0.5 * t)),
            ("fast 5 + slow 2", lambda t: 0.5 * np.exp(-5.0 * t) + 0.5 * np.exp(-2.0 * t)),
        ],
        "08_sqrt_log": [
            ("sqrt", lambda t: np.sqrt(t + 1e-3)),
            ("log", lambda t: np.log1p(20.0 * t)),
            ("t^0.3", lambda t: (t + 1e-3) ** 0.3),
        ],
        "09_wavy": [
            ("sine, 1.5 cycles", lambda t: 1.0 + 0.4 * np.sin(2 * math.pi * 1.5 * t)),
            ("sine on a ramp", lambda t: 0.3 + 0.8 * t + 0.08 * np.sin(2 * math.pi * 3 * t)),
            (
                "damped oscillation",
                lambda t: 1.0 + np.exp(-4.0 * t) * np.cos(2 * math.pi * 4 * t),
            ),
        ],
    }


def _strip_scale(w: np.ndarray) -> np.ndarray:
    # asinh keeps cold stretches visibly thin while very hot ones don't swamp the sheet.
    return np.arcsinh(w)


def _build_rows(rows: list[tuple[str, Fn]], *, n_pins: int, noise: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    t_pins = np.linspace(0.0, 1.0, n_pins)
    built = []
    for label, fn in rows:
        y = np.asarray(fn(t_pins), dtype=np.float64)
        if noise > 0.0:
            y = y + rng.normal(0.0, noise * float(np.max(np.abs(y))), size=y.size)
        y = np.maximum(y, 1e-6)
        curve = build_curve(build_trace(t_pins, y, output_name=label))
        built.append((label, fn, curve))
    return built


def _render_family(
    name: str,
    rows: list[tuple[str, Fn]],
    *,
    n_pins: int,
    noise: float,
    seed: int,
    out_dir: Path,
    w_ref: float,
) -> Path:
    t_dense = np.linspace(0.0, 1.0, 400)
    built = _build_rows(rows, n_pins=n_pins, noise=noise, seed=seed)
    w_all = [_strip_scale(c.ride.stroke_width) for _, _, c in built]

    fig, axes = plt.subplots(
        len(rows), 3, figsize=(15, 3.1 * len(rows)), gridspec_kw={"width_ratios": [1, 1.2, 1.4]}
    )
    axes = np.atleast_2d(axes)
    for r, ((label, fn, curve), w_plot) in enumerate(zip(built, w_all, strict=True)):
        ride = curve.ride
        prog = ride.progress
        L = float(ride.distance[-1]) or 1.0
        ys = float(curve.trace.scale.y_scale)

        ax = axes[r, 0]
        y_true = np.asarray(fn(t_dense), dtype=np.float64) / ys
        ax.plot(t_dense, y_true, color="#bbbbbb", lw=1, ls="--", label="truth")
        ax.plot(curve.trace.tau, curve.trace.u_mean, color="#e07b39", lw=0.9, label="dreptele (straight lines)")
        ax.plot(curve.trace.tau, curve.trace.u_mean, "o", color="#777777", ms=4, label="pins")
        ax.plot(curve.time, curve.height, color="black", lw=1.6, label="string")
        for a, b in ride.hot_windows():
            ax.axvspan(a, b, color="#ff7f0e", alpha=0.18, lw=0)
        ax.set_title(f"{label}", fontsize=10, loc="left")
        ax.set_xlim(0, 1)
        if r == 0:
            ax.legend(fontsize=7, loc="best")

        ax = axes[r, 1]
        ax.plot(prog, np.abs(ride.jerk_tan), lw=1, label="|jerk tan|")
        ax.plot(prog, np.abs(ride.jerk_norm), lw=1, label="|jerk norm|")
        ax.plot(prog, np.sqrt(ride.cabin_energy), lw=1.2, label="cabin swing")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xlim(0, 1)
        ax.set_title("ride channels on s/L", fontsize=9, loc="left")
        if r == 0:
            ax.legend(fontsize=7, ncol=2, loc="upper right")

        ax = axes[r, 2]
        # Hairline minimum so the quiet stretches stay visible (display only, heat untouched).
        half = np.maximum(0.5 * w_plot / w_ref, 0.006)
        ax.fill_between(prog, -half, half, color="black", lw=0)
        for a, b in ride.hot_segments():
            ax.axvspan(a / L, b / L, color="#ff7f0e", alpha=0.25, lw=0)
        ax.set_ylim(-0.55, 0.55)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        n_hot = len(ride.hot_segments())
        ax.set_title(
            f"taut strip (stroke width), {n_hot} burst{'s' if n_hot != 1 else ''}, "
            f"peak sqrt(heat) = {float(np.max(ride.stroke_width)):.3g}",
            fontsize=9,
            loc="left",
        )
    axes[-1, 0].set_xlabel("normalized time")
    axes[-1, 1].set_xlabel("s / L")
    axes[-1, 2].set_xlabel("s / L")
    tag = f"{n_pins} pins" + (f", {noise:.0%} noise" if noise > 0 else ", clean")
    fig.suptitle(f"{name[3:]}  ({tag})", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path = out_dir / f"{name}{'_noisy' if noise > 0 else ''}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("gallery"))
    ap.add_argument("--pins", type=int, default=15)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--invariance", action="store_true", help="only the pin-count sheet")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.invariance:
        print(render_pin_invariance(args.out))
        return
    fams = _families()
    # One absolute width scale for every sheet, so "thin" means cold everywhere.
    w_ref = max(
        float(np.max(_strip_scale(c.ride.stroke_width)))
        for rows in fams.values()
        for _, _, c in _build_rows(rows, n_pins=args.pins, noise=args.noise, seed=args.seed)
    )
    for name, rows in fams.items():
        p = _render_family(
            name,
            rows,
            n_pins=args.pins,
            noise=args.noise,
            seed=args.seed,
            out_dir=args.out,
            w_ref=w_ref,
        )
        print(p)



def render_pin_invariance(out_dir: Path, pins: tuple[int, ...] = (8, 15, 25)) -> Path:
    """Same true curve, different pin counts: do the strips agree? (box width must not be
    an artifact of how many dots you had)."""
    fams = _families()
    picks = [
        fams["05_parabola"][1],
        fams["03_logistic"][1],
        fams["02_exp_decay"][1],
        fams["06_pulse"][1],
        fams["09_wavy"][0],
    ]
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.2 * len(picks)))
    for ax, (label, fn) in zip(axes, picks, strict=True):
        for n in pins:
            t = np.linspace(0.0, 1.0, n)
            c = build_curve(build_trace(t, np.maximum(fn(t), 1e-6)))
            r = c.ride
            (ln,) = ax.plot(r.progress, r.stroke_width, lw=1.4, label=f"{n} pins")
            L = float(r.distance[-1]) or 1.0
            for a, b in r.hot_segments():
                ax.plot([a / L, b / L], [0, 0], lw=5, color=ln.get_color(), alpha=0.5)
        ax.set_title(label, fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylabel("stroke width")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("s / L   (bars at y = 0: hot bursts)")
    fig.tight_layout()
    path = out_dir / "10_pin_invariance.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
