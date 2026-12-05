"""Shape-first curve geometry, Tracer mechanics, and two-axis ghost stability."""

from retrofit.curve.builder import (
    PARAMETER_GLOSSARY,
    Curve,
    CurveConfig,
    build_curve,
    extract_window_summary,
)
from retrofit.curve.ghosts import StabilityReport, run_ghost_fleet
from retrofit.curve.pen import (
    PenKind,
    build_pen_path,
    check_flank_ceiling,
    estimate_noise,
    fillet_path,
    pchip_path,
    schoenberg_bspline_path,
)

__all__ = [
    "PARAMETER_GLOSSARY",
    "Curve",
    "CurveConfig",
    "PenKind",
    "StabilityReport",
    "build_curve",
    "build_pen_path",
    "check_flank_ceiling",
    "estimate_noise",
    "extract_window_summary",
    "fillet_path",
    "pchip_path",
    "run_ghost_fleet",
    "schoenberg_bspline_path",
]
