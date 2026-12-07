"""Retrofit: sparse time-series curve geometry and mechanistic ODE discovery."""

from retrofit.curve import Curve, build_curve
from retrofit.eval import (
    EvalCase,
    EvalOutcome,
    build_curated_cases,
    evaluate_cases,
    sample_random_cases,
)
from retrofit.io import build_trace, load_csv_trace
from retrofit.ml import ObjectMoE, load_moe, save_moe, train_moe
from retrofit.objects import Object, default_objects
from retrofit.types import (
    BoxPrediction,
    CandidateFit,
    DiscoveryResult,
    ScaleTransform,
    TraceData,
)
from retrofit.verify import discover

__all__ = [
    "BoxPrediction",
    "CandidateFit",
    "Curve",
    "DiscoveryResult",
    "EvalCase",
    "EvalOutcome",
    "Object",
    "ObjectMoE",
    "ScaleTransform",
    "TraceData",
    "build_curated_cases",
    "build_curve",
    "build_trace",
    "default_objects",
    "discover",
    "evaluate_cases",
    "load_csv_trace",
    "load_moe",
    "sample_random_cases",
    "save_moe",
    "train_moe",
]
