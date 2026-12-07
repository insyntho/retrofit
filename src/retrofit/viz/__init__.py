"""Diagnostic plotting utilities for Curve discovery and evaluation."""

from retrofit.viz.plot_discovery import plot_discovery
from retrofit.viz.plot_eval import plot_confusion_matrix, plot_eval_outcomes

__all__ = [
    "plot_confusion_matrix",
    "plot_discovery",
    "plot_eval_outcomes",
]
