"""Data structures and enums for synthetic Curve-Expert dataset generation."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from retrofit.curve.builder import Curve
from retrofit.types import FloatArray, TraceData


class ShapeType(StrEnum):
    """Canonical structural mechanism tag (plus invalid sink tag)."""

    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    BIEXPONENTIAL = "biexponential"
    MICHAELIS_MENTEN = "michaelis-menten"
    LOGISTIC = "logistic"
    GOMPERTZ = "gompertz"
    HILL = "hill"
    SQRT = "sqrt"
    LOG = "log"
    PULSE = "pulse"
    DAMPED_WAVE = "damped-wave"
    INVALID = "invalid"


VALID_SHAPE_TYPES: tuple[ShapeType, ...] = (
    ShapeType.LINEAR,
    ShapeType.EXPONENTIAL,
    ShapeType.BIEXPONENTIAL,
    ShapeType.MICHAELIS_MENTEN,
    ShapeType.LOGISTIC,
    ShapeType.GOMPERTZ,
    ShapeType.HILL,
    ShapeType.SQRT,
    ShapeType.LOG,
    ShapeType.PULSE,
    ShapeType.DAMPED_WAVE,
)


class SamplingStyle(StrEnum):
    """Timestamp distribution and replication regime for synthetic sampling."""

    UNIFORM_JITTER = "uniform-jitter"
    FRONT_LOADED = "front-loaded"
    CLUSTERED_GAP = "clustered-gap"
    REPLICATES = "replicates"


class InvalidReason(StrEnum):
    """Reason why a generated sample or feature box is tagged invalid."""

    OTHER_TYPE = "other-type"
    BAD_BOX = "bad-box"
    PURE_NOISE = "pure-noise"
    STEP_JUMP = "step-jump"
    SLOPE_KINK = "slope-kink"


@dataclass(frozen=True, slots=True)
class FeatureBox:
    """Normalized lower-left bounding box framing one mechanistic episode."""

    shape_type: ShapeType
    time_start: float
    time_end: float
    height_min: float
    height_max: float
    arc_start: float
    arc_end: float
    landmark_time: float | None = None
    valid: bool = True
    invalid_reason: InvalidReason | None = None

    def iou_1d(self, other: "FeatureBox") -> float:
        """Compute 1D normalized time intersection-over-union with another box."""
        inter = max(
            0.0,
            min(self.time_end, other.time_end) - max(self.time_start, other.time_start),
        )
        union = max(self.time_end, other.time_end) - min(self.time_start, other.time_start)
        return float(inter / union) if union > 1e-12 else 0.0

    def iou_2d(self, other: "FeatureBox") -> float:
        """Compute 2D (time, height) bounding-box intersection-over-union."""
        ix = max(0.0, min(self.time_end, other.time_end) - max(self.time_start, other.time_start))
        iy = max(
            0.0,
            min(self.height_max, other.height_max) - max(self.height_min, other.height_min),
        )
        inter = ix * iy
        area_a = max(0.0, self.time_end - self.time_start) * max(
            0.0, self.height_max - self.height_min
        )
        area_b = max(0.0, other.time_end - other.time_start) * max(
            0.0, other.height_max - other.height_min
        )
        union = area_a + area_b - inter
        return float(inter / union) if union > 1e-12 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize FeatureBox using plain-English / thing-hyphen keys."""
        return {
            "type": str(self.shape_type),
            "time-start": round(self.time_start, 5),
            "time-end": round(self.time_end, 5),
            "height-min": round(self.height_min, 5),
            "height-max": round(self.height_max, 5),
            "arc-start": round(self.arc_start, 5),
            "arc-end": round(self.arc_end, 5),
            "landmark-time": (
                round(self.landmark_time, 5) if self.landmark_time is not None else None
            ),
            "valid": self.valid,
            "reason": str(self.invalid_reason) if self.invalid_reason is not None else None,
        }


@dataclass(frozen=True, slots=True)
class TruthCurve:
    """Exact ground-truth curve, parameters, and ideal feature boxes in normalized coordinates."""

    time: FloatArray
    height: FloatArray
    slope: FloatArray
    bend: FloatArray
    params: dict[str, float]
    variant: str
    noise: float
    sampling_style: SamplingStyle
    ideal_boxes: tuple[FeatureBox, ...]

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize ground-truth record using plain-English / thing-hyphen keys."""
        out: dict[str, Any] = {
            "variant": self.variant,
            "noise": round(self.noise, 5),
            "sampling": str(self.sampling_style),
            "params": {k.replace("_", "-"): round(float(v), 6) for k, v in self.params.items()},
            "boxes": [box.to_dict() for box in self.ideal_boxes],
        }
        if include_series:
            out["series"] = {
                "time": [round(float(x), 5) for x in self.time],
                "height": [round(float(x), 5) for x in self.height],
                "slope": [round(float(x), 4) for x in self.slope],
                "bend": [round(float(x), 4) for x in self.bend],
            }
        return out


@dataclass(frozen=True, slots=True)
class GeneratedSample:
    """Paired observation trace, reconstructed Curve, window descriptors, and truth labels."""

    sample_id: str
    target_type: ShapeType
    label: ShapeType
    valid: bool
    invalid_reason: InvalidReason | None
    trace: TraceData
    curve: Curve
    truth: TruthCurve
    target_box: FeatureBox
    box_metrics: dict[str, Any]

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize generated training/eval example using plain-English / thing-hyphen keys."""
        return {
            "id": self.sample_id,
            "target-type": str(self.target_type),
            "label": str(self.label),
            "valid": self.valid,
            "reason": str(self.invalid_reason) if self.invalid_reason is not None else None,
            "box": self.target_box.to_dict(),
            "metrics": self.box_metrics,
            "curve": self.curve.to_dict(include_series=include_series),
            "truth": self.truth.to_dict(include_series=include_series),
            "sample": {
                "time": [round(float(x), 5) for x in np.asarray(self.trace.tau)],
                "height": [round(float(x), 5) for x in np.asarray(self.trace.u_mean)],
                "count": int(self.trace.tau.size),
            },
        }
