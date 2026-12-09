"""Stage-I curve representation: canonical string workbench, Ride, and pulled-taut strip."""

from lib.curve.builder import (
    PARAMETER_GLOSSARY,
    Curve,
    CurveConfig,
    build_curve,
    extract_window_summary,
)
from lib.curve.pen import (
    chord_greville_knots,
    estimate_noise,
    schoenberg_bspline_path,
    whittaker_smoother,
)
from lib.curve.ride import Ride, ride_path, ruler_profile_on_grid
from lib.curve.taut import TautString, as_taut
from lib.curve.significance import CornerTest, corner_test, corner_test_many
from lib.curve.string import (
    StringWorkbench,
    build_string,
    link_pins,
    rdp_keep_indices,
    round_corners,
)

__all__ = [
    "CornerTest",
    "Curve",
    "CurveConfig",
    "PARAMETER_GLOSSARY",
    "Ride",
    "StringWorkbench",
    "TautString",
    "as_taut",
    "build_curve",
    "build_string",
    "chord_greville_knots",
    "corner_test",
    "corner_test_many",
    "estimate_noise",
    "extract_window_summary",
    "link_pins",
    "rdp_keep_indices",
    "ride_path",
    "round_corners",
    "ruler_profile_on_grid",
    "schoenberg_bspline_path",
    "whittaker_smoother",
]
