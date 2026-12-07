"""Visual evaluation plots overlaying Alpha/Theta/Beta marks against ground-truth reality."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from lib.viz.plot_discovery import plot_discovery

if TYPE_CHECKING:
    from eval.suite import EvalOutcome


def plot_eval_outcomes(outcomes: Sequence["EvalOutcome"]) -> Figure:
    """Plot N x 2 grid with α/θ/β scanner overlays, Reality curve, and error diagnostics."""
    n = len(outcomes)
    if n == 0:
        raise ValueError("outcomes must be non-empty")

    fig, axes = plt.subplots(n, 2, figsize=(13.6, 4.35 * n), dpi=140)
    grid = np.atleast_2d(axes)

    for row, out in enumerate(outcomes):
        ax_scan = grid[row, 0]
        ax_fit = grid[row, 1]
        case = out.case
        res = out.discovery

        plot_discovery(res, title=case.title, axes=(ax_scan, ax_fit))

        if case.y_reality is not None:
            t_end_obs = float(case.trace.t[-1])
            in_obs = case.t_reality <= t_end_obs
            ax_scan.plot(
                case.t_reality[in_obs],
                case.y_reality[in_obs],
                "--",
                color="#009E73",
                lw=1.3,
                alpha=0.8,
                label="Reality",
            )

            truth_lbl = f"Reality ({case.true_object})" if case.true_object else "Reality"
            ax_fit.plot(
                case.t_reality,
                case.y_reality,
                "-",
                color="#009E73",
                lw=2.3,
                alpha=0.82,
                zorder=3,
                label=truth_lbl,
            )
            ax_fit.axvspan(
                t_end_obs, float(case.t_reality[-1]), color="#F1F5F9", alpha=0.85, zorder=0
            )
            ax_fit.legend(fontsize=7.1, loc="best", framealpha=0.88)

        if res.box_predictions:
            for txt in list(ax_scan.texts):
                if txt.get_text().startswith("w0:"):
                    txt.remove()
            truth_txt = case.true_object or "OOD"
            mark_lines = [f"Truth: {truth_txt}"] + [
                f"w{bp.window_index}: {bp.top_object} ({bp.probability:.0%}, {bp.status})"
                for bp in res.box_predictions
            ]
            ax_scan.text(
                0.02,
                0.02,
                "\n".join(mark_lines),
                transform=ax_scan.transAxes,
                fontsize=7.1,
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.88, "lw": 0.8},
            )

        if case.true_object is None:
            verdict = "OOD REJECTED (OK)" if out.matched_truth else "FALSE ACCEPT"
        else:
            winner = res.candidates[0].object_name if res.candidates else "None"
            tag = (
                "EXACT" if out.matched_truth else ("TOP-3" if out.top3_matched else f"GOT {winner}")
            )
            r_err = f"{out.reality_nrmse:.1%}" if out.reality_nrmse is not None else "n/a"
            f_err = f"{out.future_nrmse:.1%}" if out.future_nrmse is not None else "n/a"
            verdict = f"{tag} | Reality Err: {r_err} | Future Err: {f_err}"

        ax_fit.set_title(f"{case.title} — {verdict}", fontsize=9.8, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    object_names: Sequence[str],
    *,
    title: str = "ObjectMoE Validation Confusion Matrix",
) -> Figure:
    """Plot row-normalized Object classification confusion matrix."""
    n = len(object_names)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm_cm = cm / row_sums

    fig, ax = plt.subplots(figsize=(max(6.5, 0.72 * n), max(5.5, 0.65 * n)), dpi=140)
    im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall")

    ticks = np.arange(n)
    ax.set_xticks(ticks, labels=object_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(ticks, labels=object_names, fontsize=8.5)
    ax.set_xlabel("MoE Prediction", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("True Object", fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold")

    for i in range(n):
        for j in range(n):
            count = int(cm[i, j])
            if count > 0:
                color = "white" if norm_cm[i, j] > 0.55 else "#111111"
                ax.text(j, i, str(count), ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    return fig
