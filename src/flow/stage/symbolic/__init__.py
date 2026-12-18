"""Stage I strictly parameter-free symbolic perception, algebra, and planning."""

from __future__ import annotations

from src.flow.stage.symbolic.handoff import SymbolicEstimate, build_handoff
from src.flow.stage.symbolic.infer import InferenceResult, RegimePrediction, infer_symbolic
from src.flow.stage.symbolic.ingest import from_arrays, load_csv
from src.flow.stage.symbolic.object import build, build_segment_object, ensure_object_compat
from src.flow.stage.symbolic.perceive import perceive
from src.flow.stage.symbolic.plan import GeometricPlan, plan_next_samples
from src.flow.stage.symbolic.verify_algebra import VerifiedSymbolic, verify_symbolic

__all__ = [
    "GeometricPlan",
    "InferenceResult",
    "RegimePrediction",
    "SymbolicEstimate",
    "VerifiedSymbolic",
    "build",
    "build_handoff",
    "build_segment_object",
    "ensure_object_compat",
    "from_arrays",
    "infer_symbolic",
    "load_csv",
    "perceive",
    "plan_next_samples",
    "verify_symbolic",
]
