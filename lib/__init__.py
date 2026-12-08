"""Core Retrofit library: curve geometry, ODE objects, I/O, and Radau verification."""

from lib.curve import Curve, build_curve
from lib.io import build_trace, load_csv_trace
from lib.objects import Object, default_objects
from lib.runes import Chart, Rune, RuneCombo, StringShape, read_string_shape
from lib.types import (
    BoxPrediction,
    CandidateFit,
    DiscoveryResult,
    ScaleTransform,
    Stage1Result,
    Stage2Result,
    TraceData,
)
from lib.verify import discover, stage1_read_shape, stage2_fit_parameters

__all__ = [
    "BoxPrediction",
    "CandidateFit",
    "Chart",
    "Curve",
    "DiscoveryResult",
    "Object",
    "Rune",
    "RuneCombo",
    "ScaleTransform",
    "Stage1Result",
    "Stage2Result",
    "StringShape",
    "TraceData",
    "build_curve",
    "build_trace",
    "default_objects",
    "discover",
    "load_csv_trace",
    "read_string_shape",
    "stage1_read_shape",
    "stage2_fit_parameters",
]
