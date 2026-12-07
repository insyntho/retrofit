"""Computed answer keys: label any window of a curve by AICc model comparison (E-003 C1)."""

from src.gen.labeler.families import FAMILIES, Form
from src.gen.labeler.label import (
    LabeledWindow,
    TypeFit,
    WindowLabel,
    aicc,
    candidate_windows,
    fit_type,
    label_all_windows,
    label_window,
    minimal_type_window,
    observations,
)

__all__ = [
    "FAMILIES",
    "Form",
    "LabeledWindow",
    "TypeFit",
    "WindowLabel",
    "aicc",
    "candidate_windows",
    "fit_type",
    "label_all_windows",
    "label_window",
    "minimal_type_window",
    "observations",
]
