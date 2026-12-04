"""Matplotlib visualization of trajectory, breadcrumbs, Alpha cuts, and Alpha/Theta/Beta boxes."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from retrofit.types import Beta, ScanResult, Theta

_BETA_STYLES = {
    1: ("#0072B2", "+L"),
    -1: ("#D55E00", "-L"),
    0: ("#6C757D", "Bend"),
}


def _beta_label(box: Beta) -> tuple[str, str]:
    color, tag = _BETA_STYLES.get(box.curvature_sign, ("#6C757D", "Bend"))
    if box.max_z_log >= 2.0 and box.curvature_sign == 1 and box.u_end < box.u_start:
        tag = "+L (log)"
    return color, f"β{box.index}: {tag}"


def _theta_label(box: Theta) -> str:
    if box.is_periodic:
        return f"θ{box.index}: W×{box.cycle_count}"
    return f"θ{box.index}"


def plot_scan(
    result: ScanResult,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    physical_units: bool = True,
) -> Axes:
    """Plot dots, polyline, smooth trajectory +-2sigma, breadcrumbs, and Alpha/Theta/Beta boxes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)

    traj = result.trajectory
    trace = traj.trace
    scale = trace.scale

    x_traj = scale.to_t(traj.tau) if physical_units else traj.tau
    y_traj = scale.to_y(traj.u) if physical_units else traj.u
    y_band = scale.to_y(2.0 * traj.sigma_u) if physical_units else 2.0 * traj.sigma_u
    x_obs = trace.t if physical_units else trace.tau
    y_mean = scale.to_y(trace.u_mean) if physical_units else trace.u_mean

    ax.fill_between(
        x_traj,
        np.maximum(y_traj - y_band, 0.0),
        y_traj + y_band,
        color="#4C78A8",
        alpha=0.16,
        label="±2σ band",
    )
    ax.plot(x_obs, y_mean, "--", color="#999999", lw=1.0, alpha=0.8, label="Polyline")
    ax.plot(x_traj, y_traj, color="#1F4E79", lw=2.0, label="Smooth trajectory")

    if trace.y_raw.shape[1] > 1:
        y_reps = trace.y_raw if physical_units else scale.to_u(trace.y_raw)
        for rep_idx in range(y_reps.shape[1]):
            ax.scatter(x_obs, y_reps[:, rep_idx], s=14, color="#666666", alpha=0.45, zorder=3)
    ax.scatter(x_obs, y_mean, s=30, color="#111111", zorder=4, label="Samples")

    x_crumbs = np.array(
        [scale.to_t(c.tau) if physical_units else c.tau for c in result.breadcrumbs]
    )
    y_crumbs = np.array([scale.to_y(c.u) if physical_units else c.u for c in result.breadcrumbs])
    ax.scatter(x_crumbs, y_crumbs, s=16, marker="o", color="#E69F00", zorder=5, label="Breadcrumbs")

    for cut in result.alpha_cuts:
        x_cut = scale.to_t(cut) if physical_units else cut
        ax.axvline(x_cut, color="#2CA02C", ls=":", lw=1.5, alpha=0.9)

    x_span = max(float(x_traj[-1] - x_traj[0]), 1e-6)
    y_span = max(float(np.ptp(y_traj)), 1e-6)
    max_label_y = float(np.max(y_traj))

    for alpha in result.alphas:
        x0 = scale.to_t(alpha.tau_start) if physical_units else alpha.tau_start
        x1 = scale.to_t(alpha.tau_end) if physical_units else alpha.tau_end
        y0 = scale.to_y(alpha.u_min) if physical_units else alpha.u_min
        y1 = scale.to_y(alpha.u_max) if physical_units else alpha.u_max
        pad = y_span * 0.035
        yb = max(y0 - pad, 0.0) if y0 >= 0.0 else y0 - pad
        yt = y1 + pad
        ax.add_patch(
            Rectangle(
                (x0, yb),
                max(x1 - x0, 1e-6),
                yt - yb,
                lw=1.1,
                ls="--",
                edgecolor="#2CA02C",
                facecolor="#2CA02C",
                alpha=0.03,
                zorder=1,
            )
        )
        ax.add_patch(
            Rectangle(
                (x0, yb),
                max(x1 - x0, 1e-6),
                yt - yb,
                lw=1.1,
                ls="--",
                edgecolor="#2CA02C",
                facecolor="none",
                alpha=0.7,
                zorder=2,
            )
        )
        ax.text(
            x1 - x_span * 0.01,
            yb + pad * 0.2,
            f"α{alpha.index}",
            fontsize=8.0,
            fontweight="bold",
            color="#2CA02C",
            va="bottom",
            ha="right",
        )

    for theta in result.thetas:
        x0 = scale.to_t(theta.tau_start) if physical_units else theta.tau_start
        x1 = scale.to_t(theta.tau_end) if physical_units else theta.tau_end
        y0 = scale.to_y(theta.u_min) if physical_units else theta.u_min
        y1 = scale.to_y(theta.u_max) if physical_units else theta.u_max
        pad = y_span * 0.025
        yb = max(y0 - pad, 0.0) if y0 >= 0.0 else y0 - pad
        yt = y1 + pad
        ax.add_patch(
            Rectangle(
                (x0, yb),
                max(x1 - x0, 1e-6),
                yt - yb,
                lw=1.4,
                ls="-.",
                edgecolor="#6A3D9A",
                facecolor="none",
                alpha=0.85,
                zorder=4,
            )
        )
        lbl_y = yt + y_span * 0.01
        max_label_y = max(max_label_y, lbl_y + y_span * 0.06)
        ax.text(
            x1,
            lbl_y,
            _theta_label(theta),
            fontsize=8.0,
            fontweight="bold",
            color="#6A3D9A",
            va="bottom",
            ha="right",
        )

    for beta in result.betas:
        x0 = scale.to_t(beta.tau_start) if physical_units else beta.tau_start
        x1 = scale.to_t(beta.tau_end) if physical_units else beta.tau_end
        y0 = scale.to_y(beta.u_min) if physical_units else beta.u_min
        y1 = scale.to_y(beta.u_max) if physical_units else beta.u_max
        pad = max((y1 - y0) * 0.06, y_span * 0.015)
        yb = max(y0 - pad, 0.0) if y0 >= 0.0 else y0 - pad
        yt = y1 + pad
        color, label = _beta_label(beta)
        ax.add_patch(
            Rectangle(
                (x0, yb),
                max(x1 - x0, 1e-6),
                yt - yb,
                lw=1.4,
                edgecolor=color,
                facecolor=color,
                alpha=0.14,
                zorder=3,
            )
        )
        ax.add_patch(
            Rectangle(
                (x0, yb),
                max(x1 - x0, 1e-6),
                yt - yb,
                lw=1.5,
                edgecolor=color,
                facecolor="none",
                zorder=6,
            )
        )
        lbl_y = yt + y_span * 0.008
        max_label_y = max(max_label_y, lbl_y + y_span * 0.05)
        ax.text(
            x0,
            lbl_y,
            label,
            fontsize=7.5,
            fontweight="bold",
            color=color,
            va="bottom",
            ha="left",
        )

    cur_ymin, cur_ymax = ax.get_ylim()
    if max_label_y > cur_ymax:
        ax.set_ylim(cur_ymin, max_label_y)
    ax.set_xlabel("Time" if physical_units else "tau")
    ax.set_ylabel(trace.output_name if physical_units else "u")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(alpha=0.22)
    return ax


def plot_scan_gallery(
    items: Sequence[tuple[str, ScanResult]],
    *,
    ncols: int = 2,
    physical_units: bool = True,
) -> Figure:
    """Plot a multi-panel grid of ScanResults for visual inspection."""
    n = len(items)
    nrows = max(1, (n + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.0 * nrows), dpi=140)
    flat_axes = np.atleast_1d(axes).ravel()

    for idx, (title, res) in enumerate(items):
        ax = flat_axes[idx]
        plot_scan(res, ax=ax, title=title, physical_units=physical_units)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="best", framealpha=0.85)

    for idx in range(n, flat_axes.size):
        flat_axes[idx].set_visible(False)

    fig.tight_layout()
    return fig
