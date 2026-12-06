"""Shape-first curve geometry and the physical Tracer (train, roller coaster, cable car)."""

from retrofit.curve.builder import (
    PARAMETER_GLOSSARY,
    Curve,
    CurveConfig,
    build_curve,
    extract_window_summary,
)
from retrofit.curve.pen import (
    PenKind,
    build_pen_path,
    check_flank_ceiling,
    estimate_noise,
    fillet_path,
    pchip_path,
    schoenberg_bspline_path,
)
from retrofit.curve.ride import ExactPath, Ride, ride_path

__all__ = [
    "PARAMETER_GLOSSARY",
    "Curve",
    "CurveConfig",
    "ExactPath",
    "PenKind",
    "Ride",
    "build_curve",
    "build_pen_path",
    "check_flank_ceiling",
    "estimate_noise",
    "extract_window_summary",
    "fillet_path",
    "pchip_path",
    "ride_path",
    "schoenberg_bspline_path",
]
