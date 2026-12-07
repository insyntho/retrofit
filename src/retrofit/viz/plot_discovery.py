"""Two-panel discovery visualizer: Curve & ruler windows + Radau ODE fit & next t*."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from retrofit.types import DiscoveryResult

_FIT_COLORS = ("#1F4E79", "#D55E00", "#009E73")
_FIT_STYLES = ("-", "--", ":")


def plot_discovery(
    result: DiscoveryResult,
    *,
    title: str | None = None,
    axes: tuple[Axes, Axes] | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot left Curve geometry and right Radau ODE fits, Antimony snippet, and next t*."""
    if axes is None:
        fig, pair = plt.subplots(1, 2, figsize=(13.0, 4.4), dpi=140)
        ax_scan, ax_fit = pair[0], pair[1]
    else:
        ax_scan, ax_fit = axes
        fig = ax_scan.figure

    curve = result.curve
    trace = curve.trace
    t_curve = trace.scale.to_t(curve.time)
    y_curve = trace.scale.to_y(curve.height)
    y_obs = trace.scale.to_y(trace.u_mean)

    ax_scan.plot(t_curve, y_curve, color="#1F4E79", lw=2.0, label="Spline")
    ax_scan.scatter(trace.t, y_obs, s=30, color="#111111", zorder=5, label="Samples")
    for w_idx, (w0, w1) in enumerate(curve.ride.hot_windows()):
        t0_w = float(trace.scale.to_t(w0))
        t1_w = float(trace.scale.to_t(w1))
        ax_scan.axvspan(
            t0_w,
            t1_w,
            color="#F59E0B",
            alpha=0.16,
            label="Ruler window" if w_idx == 0 else None,
        )
    ax_scan.set_xlabel("Time")
    ax_scan.set_ylabel(trace.output_name)
    ax_scan.set_title(
        f"{title} — Curve" if title else "Spline & Ruler Windows",
        fontsize=10,
        fontweight="bold",
    )
    ax_scan.legend(fontsize=7.3, loc="best", framealpha=0.88)
    ax_scan.grid(alpha=0.22)

    if result.box_predictions:
        pred_lines = [
            f"w{bp.window_index}: {bp.top_object} ({bp.probability:.0%}, {bp.status})"
            for bp in result.box_predictions
        ]
        ax_scan.text(
            0.02,
            0.02,
            "\n".join(pred_lines),
            transform=ax_scan.transAxes,
            fontsize=7.2,
            va="bottom",
            ha="left",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.85, "lw": 0.8},
        )

    ax_fit.scatter(trace.t, y_obs, s=34, color="#111111", zorder=5, label="Samples")

    if result.status == "none_found" or not result.candidates:
        if result.candidates:
            best = result.candidates[0]
            ax_fit.plot(
                best.t_sim,
                best.y_sim,
                "--",
                color="#888888",
                lw=1.5,
                label=f"Best attempt: {best.object_name} (NRMSE={best.nrmse:.0%})",
            )
        ax_fit.text(
            0.5,
            0.5,
            "NONE FOUND WITHIN NOISE FLOOR\n(Out-of-vocabulary / non-ODE signal)",
            transform=ax_fit.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#B00020",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFF0F0", "edgecolor": "#B00020"},
        )
    else:
        for idx, cand in enumerate(result.candidates[:3]):
            tie_tag = " [TIE]" if cand.indistinguishable else ""
            sloppy_tag = (
                f" | sloppy: {','.join(cand.sloppy_params)}"
                if cand.sloppy_params and idx == 0
                else ""
            )
            lbl = f"#{idx + 1} {cand.object_name} ({cand.akaike_weight:.0%}{tie_tag}){sloppy_tag}"
            ax_fit.plot(
                cand.t_sim,
                cand.y_sim,
                linestyle=_FIT_STYLES[idx],
                color=_FIT_COLORS[idx],
                lw=2.2 if idx == 0 else 1.5,
                alpha=0.95 if idx == 0 else 0.85,
                label=lbl,
            )

        if result.next_sample_t is not None:
            ax_fit.axvline(
                result.next_sample_t,
                color="#CC79A7",
                ls="-.",
                lw=1.8,
                label=f"Measure next: t*={result.next_sample_t:.2g}",
            )

        winner = result.candidates[0]
        is_rising = float(y_obs[-1]) >= float(y_obs[0])
        tx, ha = (0.98, "right") if is_rising else (0.02, "left")
        ax_fit.text(
            tx,
            0.03,
            winner.antimony,
            transform=ax_fit.transAxes,
            fontsize=6.8,
            family="monospace",
            va="bottom",
            ha=ha,
            bbox={
                "boxstyle": "round,pad=0.32",
                "facecolor": "#F8FAFC",
                "edgecolor": "#CBD5E1",
                "alpha": 0.90,
            },
        )

    ax_fit.axvline(trace.t[-1], color="#AAAAAA", ls=":", lw=1.0)
    ax_fit.set_xlabel("Time")
    ax_fit.set_ylabel(trace.output_name)
    fit_title = f"{title} — Radau Verification" if title else "Radau Simulation & Antimony"
    ax_fit.set_title(fit_title, fontsize=10, fontweight="bold")
    ax_fit.legend(fontsize=7.3, loc="best", framealpha=0.88)
    ax_fit.grid(alpha=0.22)
    return fig, (ax_scan, ax_fit)
