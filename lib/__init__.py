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
    TraceData,
)
from lib.verify import discover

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
    "StringShape",
    "TraceData",
    "build_curve",
    "build_trace",
    "default_objects",
    "discover",
    "load_csv_trace",
    "read_string_shape",
]
