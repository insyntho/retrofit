"""Computed answer keys: label any window of a curve by AICc model comparison (E-003 C1)."""

from src.gen.labeler.families import (
    Form,
    build_combo_form,
    build_form,
    frontier_runes,
    rivals_for,
)
from src.gen.labeler.label import (
    FactorConfidence,
    Fit,
    LabeledWindow,
    WindowLabel,
    aicc,
    candidate_windows,
    factor_confidence_sets,
    fit_rune,
    label_all_windows,
    label_window,
    minimal_rune_window,
    observations,
    required_margin,
    verdict_from_margins,
)

__all__ = [
    "FactorConfidence",
    "Fit",
    "Form",
    "LabeledWindow",
    "WindowLabel",
    "aicc",
    "build_combo_form",
    "build_form",
    "candidate_windows",
    "factor_confidence_sets",
    "fit_rune",
    "frontier_runes",
    "label_all_windows",
    "label_window",
    "minimal_rune_window",
    "observations",
    "required_margin",
    "rivals_for",
    "verdict_from_margins",
]
