"""Diagnostic plotting utilities for smooth trajectories, car scans, discovery, and eval."""

from retrofit.viz.plot_discovery import plot_discovery
from retrofit.viz.plot_eval import plot_confusion_matrix, plot_eval_outcomes
from retrofit.viz.plot_scan import plot_scan, plot_scan_gallery

__all__ = [
    "plot_confusion_matrix",
    "plot_discovery",
    "plot_eval_outcomes",
    "plot_scan",
    "plot_scan_gallery",
]
