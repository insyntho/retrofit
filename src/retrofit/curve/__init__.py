"""Shape-first curve geometry and the physical Tracer (train, roller coaster, cable car)."""

from retrofit.curve.builder import (
    PARAMETER_GLOSSARY,
    Curve,
    CurveConfig,
    build_curve,
    extract_window_summary,
)
from retrofit.curve.pen import (
    check_flank_ceiling,
    estimate_noise,
    fit_adaptive_bspline,
    schoenberg_bspline_path,
    whittaker_smoother,
)
from retrofit.curve.ride import ExactPath, Ride, ride_path

__all__ = [
    "PARAMETER_GLOSSARY",
    "Curve",
    "CurveConfig",
    "ExactPath",
    "Ride",
    "build_curve",
    "check_flank_ceiling",
    "estimate_noise",
    "extract_window_summary",
    "fit_adaptive_bspline",
    "ride_path",
    "schoenberg_bspline_path",
    "whittaker_smoother",
]
