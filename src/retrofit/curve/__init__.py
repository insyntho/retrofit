"""Shape-first curve representation: adaptive cubic B-spline, Rollercoaster, Gondola, and Ruler."""

from retrofit.curve.builder import (
    PARAMETER_GLOSSARY,
    Curve,
    CurveConfig,
    build_curve,
    extract_window_summary,
)
from retrofit.curve.pen import (
    estimate_noise,
    fit_adaptive_bspline,
    schoenberg_bspline_path,
    whittaker_smoother,
)
from retrofit.curve.ride import Ride, ride_path, ruler_profile_on_grid
from retrofit.curve.significance import CornerTest, corner_test, corner_test_many

__all__ = [
    "CornerTest",
    "Curve",
    "CurveConfig",
    "PARAMETER_GLOSSARY",
    "Ride",
    "build_curve",
    "corner_test",
    "corner_test_many",
    "estimate_noise",
    "extract_window_summary",
    "fit_adaptive_bspline",
    "ride_path",
    "ruler_profile_on_grid",
    "schoenberg_bspline_path",
    "whittaker_smoother",
]
