"""Reporting and visualization for Stage I symbolic handoff and Stage II verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from lib.gauge import GaugeSlice
from lib.object_field import AnalogObject
from lib.saliency import SaliencyReport
from src.flow.stage.numeric.antimony import export_antimony
from src.flow.stage.numeric.score import VerificationResult
from src.flow.stage.symbolic.handoff import SymbolicEstimate

matplotlib.use("Agg")


def _plot_object_valley(
    path: Path,
    gauge: GaugeSlice,
    obj: AnalogObject,
    saliency: SaliencyReport,
    handoff: SymbolicEstimate,
) -> None:
    """Plot Stage I raw dots, positive C^2 Analog Object, 95% Valley, kinks, and planner."""
    fig = Figure(figsize=(9.5, 5.2), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    t_grid = gauge.to_t(obj.grid)
    y_obj = gauge.to_y(obj.f)
    y_lo = gauge.to_y(obj.lower)
    y_hi = gauge.to_y(obj.upper)

    # Highlight Nyquist blind-spot gaps (> 25% of horizon)
    nyquist_warnings = handoff.plan.get("nyquist_warnings", [])
    for idx_w, warn in enumerate(nyquist_warnings):
        ax.axvspan(
            float(warn["t_lo"]),
            float(warn["t_hi"]),
            color="#f59e0b",
            alpha=0.10,
            label="Nyquist gap (>25%)" if idx_w == 0 else None,
        )

    # Shaded 95% Valley of Uncertainty & C^2 Analog Object
    ax.fill_between(t_grid, y_lo, y_hi, color="#3b82f6", alpha=0.20, label="95% Valley")
    ax.plot(t_grid, y_obj, color="#1d4ed8", lw=2.2, label="Stage I Analog Object f*")

    # Certified NOT C^0 switch lines
    for idx_k, k_tau in enumerate(saliency.kink_taus):
        t_k = float(gauge.to_t(k_tau))
        ax.axvline(
            t_k,
            color="#dc2626",
            ls="--",
            lw=1.6,
            label="Certified C^0 switch (⧺)" if idx_k == 0 else None,
        )

    # Raw dots, optional inferred origin anchor, and flagged LOO outliers
    ax.scatter(
        gauge.t_raw,
        gauge.y_raw,
        s=42,
        facecolor="white",
        edgecolor="#0f172a",
        linewidth=1.4,
        zorder=5,
        label=f"Raw dots (n={gauge.n_raw})",
    )
    if gauge.origin_prepended:
        ax.scatter(
            [0.0],
            [0.0],
            s=48,
            marker="D",
            facecolor="#94a3b8",
            edgecolor="#0f172a",
            linewidth=1.1,
            zorder=5,
            label="Inferred origin (0, 0)",
        )
    if saliency.outlier_indices:
        o_idx = np.asarray(saliency.outlier_indices, dtype=np.int64)
        ax.scatter(
            gauge.t[o_idx],
            gauge.y[o_idx],
            s=95,
            facecolor="none",
            edgecolor="#ef4444",
            linewidth=2.0,
            zorder=6,
            label="LOO NFA outlier",
        )

    # Next-sample geometric planner target arrows
    y_span = max(float(np.max(y_hi)) - min(0.0, float(np.min(y_lo))), gauge.y_max, 1e-6)
    targets = handoff.plan.get("t_next_candidates", [])
    for rank_i, cand in enumerate(targets):
        t_star = float(cand["t"])
        tau_star = float(cand["tau"])
        y_at = float(gauge.to_y(obj.eval(tau_star)))
        y_top = float(gauge.to_y(obj.eval_valley(tau_star)[1]))
        arrow_y = y_top + 0.12 * y_span
        ax.annotate(
            f"next #{rank_i + 1}\nt={t_star:.3g}",
            xy=(t_star, y_at),
            xytext=(t_star, arrow_y),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#047857",
            fontweight="bold" if rank_i == 0 else "normal",
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
            zorder=7,
        )

    # Top Stage I equivalence class subtitle
    if handoff.equivalence_classes and handoff.equivalence_classes[0]["members"]:
        top_trees = ", ".join(m["tree"] for m in handoff.equivalence_classes[0]["members"][:4])
    else:
        top_trees = "none"

    flags: list[str] = []
    if handoff.is_flat_null:
        flags.append("FLAT NULL")
    elif handoff.best_null is not None:
        flags.append(f"NULL:{handoff.best_null}")
    if handoff.is_switched:
        flags.append(f"SWITCHED({len(handoff.kink_taus)})")
    if handoff.extrapolation_bifurcation:
        flags.append("EXTRAP BIFURCATION")
    flag_txt = " | ".join(flags) if flags else "SMOOTH"

    ax.set_title(
        f"{gauge.name} — Stage I Object & Valley [{flag_txt}]\n"
        f"Top Eq. Class: {top_trees}   (est_extra_n={handoff.plan['est_extra_n']})",
        fontsize=10.5,
        loc="left",
    )
    ax.set_xlabel(gauge.columns[0])
    ax.set_ylabel(gauge.columns[1])
    ax.set_ylim(
        bottom=min(0.0, float(np.min(y_lo))) - 0.04 * y_span,
        top=float(np.max(y_hi)) + 0.28 * y_span,
    )
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="best", fontsize=8, framealpha=0.88)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def _plot_verification(
    path: Path,
    gauge: GaugeSlice,
    obj: AnalogObject,
    handoff: SymbolicEstimate,
    verification: VerificationResult,
) -> None:
    """Plot Stage II raw-dot verification comparing Object+Valley and top ranked fits."""
    fig = Figure(figsize=(11.5, 5.2), dpi=150)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[0, 1])

    t_grid = gauge.to_t(obj.grid)
    ax.fill_between(
        t_grid,
        gauge.to_y(obj.lower),
        gauge.to_y(obj.upper),
        color="#93c5fd",
        alpha=0.22,
        label="Stage I 95% Valley",
    )
    ax.plot(t_grid, gauge.to_y(obj.f), color="#64748b", lw=1.4, ls=":", label="Stage I Object f*")

    t_dense = np.linspace(0.0, gauge.t_max, 300, dtype=np.float64)
    styles = [
        ("#7c3aed", "-", 2.4),
        ("#059669", "--", 1.6),
        ("#d97706", "-.", 1.5),
    ]
    for idx, cand in enumerate(verification.ranked[:3]):
        color, ls, lw = styles[idx]
        y_fit = cand.fit.eval_fn(t_dense)
        lbl = f"#{idx + 1} {cand.fit.tree} (NRMSE={cand.raw_nrmse:.4f})"
        ax.plot(t_dense, y_fit, color=color, ls=ls, lw=lw, label=lbl, zorder=4 - idx * 0.2)

    ax.scatter(
        gauge.t_raw,
        gauge.y_raw,
        s=44,
        facecolor="white",
        edgecolor="#0f172a",
        linewidth=1.4,
        zorder=6,
        label="Raw measured dots",
    )
    for k_tau in handoff.kink_taus:
        ax.axvline(float(gauge.to_t(k_tau)), color="#dc2626", ls="--", lw=1.2, alpha=0.8)

    badge = "EQ VERIFIED" if verification.equivalence_verified else "OUTSIDE TOP EQ"
    ax.set_title(
        f"{gauge.name} — Stage II Raw-Dot Verification [{badge}]\n"
        f"Best: {verification.best.fit.tree}  ({verification.best.fit.autonomy})",
        fontsize=10.5,
        loc="left",
    )
    ax.set_xlabel(gauge.columns[0])
    ax.set_ylabel(gauge.columns[1])
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)

    # Right panel: crisp AICc / NRMSE ranking table
    ax_tbl.axis("off")
    col_labels = ["#", "Tree", "p", "NRMSE", "AICc", "Pos", "S1"]
    table_rows: list[list[str]] = []
    for idx, cand in enumerate(verification.ranked[:8]):
        tree_short = cand.fit.tree if len(cand.fit.tree) <= 22 else cand.fit.tree[:19] + "..."
        table_rows.append(
            [
                str(idx + 1),
                tree_short,
                str(cand.fit.n_params),
                f"{cand.raw_nrmse:.4f}",
                f"{cand.aicc:.1f}",
                "OK" if cand.is_positive else "NEG",
                f"C{cand.stage1_class_rank}" if cand.stage1_class_rank >= 0 else "-",
            ]
        )

    tbl = ax_tbl.table(
        cellText=table_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.35)
    for (r_idx, _), cell in tbl.get_celld().items():
        if r_idx == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold")
        elif r_idx == 1:
            cell.set_facecolor("#ede9fe")
    ax_tbl.set_title("Stage II Ranked Fits (Raw Dots)", fontsize=10, loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def _write_curve_csv(
    path: Path,
    gauge: GaugeSlice,
    obj: AnalogObject,
    verification: VerificationResult,
    n_points: int = 256,
) -> None:
    tau_dense = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    t_dense = gauge.to_t(tau_dense)
    f_dense = gauge.to_y(obj.eval(tau_dense))
    lo_dense, hi_dense = obj.eval_valley(tau_dense)
    y_lo = gauge.to_y(lo_dense)
    y_hi = gauge.to_y(hi_dense)
    y_fit = verification.best.fit.eval_fn(t_dense)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "object_f", "valley_lower", "valley_upper", "fit_y"])
        for t_v, f_v, lo_v, hi_v, fit_v in zip(
            t_dense, f_dense, y_lo, y_hi, y_fit, strict=True
        ):
            writer.writerow(
                [
                    f"{float(t_v):.8g}",
                    f"{float(f_v):.8g}",
                    f"{float(lo_v):.8g}",
                    f"{float(hi_v):.8g}",
                    f"{float(fit_v):.8g}",
                ]
            )


def write_report(
    out_dir: str | Path,
    gauge: GaugeSlice,
    obj: AnalogObject,
    saliency: SaliencyReport,
    handoff: SymbolicEstimate,
    verification: VerificationResult | None = None,
) -> dict[str, Any]:
    """Write Stage I symbolic artifacts and optional Stage II verification outputs."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    handoff_path = handoff.save_json(dest / "handoff.json")
    valley_png = dest / "object_valley.png"
    _plot_object_valley(valley_png, gauge, obj, saliency, handoff)

    files: dict[str, str] = {
        "handoff_json": str(handoff_path),
        "object_valley_png": str(valley_png),
    }

    summary: dict[str, Any] = {
        "out_dir": str(dest),
        "name": gauge.name,
        "files": files,
        "is_switched": handoff.is_switched,
        "is_flat_null": handoff.is_flat_null,
        "top_stage1_trees": (
            [m["tree"] for m in handoff.equivalence_classes[0]["members"]]
            if handoff.equivalence_classes
            else []
        ),
    }

    if verification is not None:
        ver_json = dest / "verification.json"
        ver_json.write_text(
            json.dumps(verification.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        ant_path = dest / "model.ant"
        ant_path.write_text(export_antimony(gauge, verification.best), encoding="utf-8")

        curve_csv = dest / "curve.csv"
        _write_curve_csv(curve_csv, gauge, obj, verification)

        ver_png = dest / "verification.png"
        _plot_verification(ver_png, gauge, obj, handoff, verification)

        files.update(
            {
                "verification_json": str(ver_json),
                "model_ant": str(ant_path),
                "curve_csv": str(curve_csv),
                "verification_png": str(ver_png),
            }
        )
        summary.update(
            {
                "best_tree": verification.best.fit.tree,
                "best_autonomy": verification.best.fit.autonomy,
                "best_raw_nrmse": verification.best.raw_nrmse,
                "best_aicc": verification.best.aicc,
                "equivalence_verified": verification.equivalence_verified,
            }
        )

    return summary
