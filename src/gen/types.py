"""Rune grammar and data structures for synthetic curve generation.

A curve shape is a structured ``RuneSpec`` combining one of three central nuclei
(``plain``, ``log-height``, ``logit``) with shape modifiers:

- ``x_axis``: ``x`` or ``log-x`` (coordinate chart on the horizontal axis)
- ``components``: ``1`` or ``2`` (single mode vs two-component exponential mixture)
- ``sign``: ``+1`` or ``-1`` (same-sign vs opposite-sign second component, e.g. Bateman pulse)

Legacy ``ShapeType`` eponyms are retained as transition aliases for downstream code.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from lib.curve.builder import Curve
from lib.types import FloatArray, TraceData


class Nucleus(StrEnum):
    """The three central coordinate-chart runes."""

    PLAIN = "plain"
    LOG_HEIGHT = "log-height"
    LOGIT = "logit"


class XAxis(StrEnum):
    """Horizontal coordinate modifier for a rune."""

    X = "x"
    LOG_X = "log-x"


@dataclass(frozen=True, slots=True)
class RuneSpec:
    """Structured rune stack: one nucleus plus shape modifiers."""

    nucleus: Nucleus
    x_axis: XAxis = XAxis.X
    components: int = 1
    sign: int = 1

    def __post_init__(self) -> None:
        if self.components not in (1, 2):
            raise ValueError(f"components must be 1 or 2, got {self.components}")
        if self.sign not in (-1, 1):
            raise ValueError(f"sign must be +1 or -1, got {self.sign}")
        if self.components == 2 and (
            self.nucleus is not Nucleus.LOG_HEIGHT or self.x_axis is not XAxis.X
        ):
            raise ValueError("components=2 is only defined for log-height on linear x")
        if self.components == 1 and self.sign != 1:
            raise ValueError("sign=-1 is only a shape modifier when components=2")
        if self.nucleus is Nucleus.LOGIT and self.x_axis is XAxis.LOG_X:
            raise ValueError("logit collapses x and log-x into one rune (Nucleus.LOGIT, XAxis.X)")

    @property
    def key(self) -> str:
        """Canonical kebab-case identifier for this rune stack."""
        if self.components == 2:
            tag = "pos" if self.sign > 0 else "neg"
            return f"{self.nucleus.value}-2-{tag}"
        if self.x_axis is XAxis.LOG_X:
            return f"{self.nucleus.value}-log-x"
        return self.nucleus.value

    def __str__(self) -> str:
        return self.key

    def to_dict(self) -> dict[str, Any]:
        """Serialize rune stack using kebab-case keys."""
        return {
            "key": self.key,
            "nucleus": str(self.nucleus),
            "x-axis": str(self.x_axis),
            "components": self.components,
            "sign": "+" if self.sign > 0 else "-",
        }


# Canonical conference rune set: 3 nuclei + modifiers, 7 pure analytic runes.
# Logit covers both symmetric (x) and skewed (log-x / Hill) S-switches as two forms of one rune.
PLAIN_X = RuneSpec(Nucleus.PLAIN, XAxis.X)
PLAIN_LOG_X = RuneSpec(Nucleus.PLAIN, XAxis.LOG_X)
LOG_HEIGHT_X = RuneSpec(Nucleus.LOG_HEIGHT, XAxis.X, components=1, sign=1)
LOG_HEIGHT_LOG_X = RuneSpec(Nucleus.LOG_HEIGHT, XAxis.LOG_X, components=1, sign=1)
LOG_HEIGHT_X2_POS = RuneSpec(Nucleus.LOG_HEIGHT, XAxis.X, components=2, sign=1)
LOG_HEIGHT_X2_NEG = RuneSpec(Nucleus.LOG_HEIGHT, XAxis.X, components=2, sign=-1)
LOGIT_X = RuneSpec(Nucleus.LOGIT, XAxis.X)

CONFERENCE_RUNES: tuple[RuneSpec, ...] = (
    PLAIN_X,
    PLAIN_LOG_X,
    LOG_HEIGHT_X,
    LOG_HEIGHT_LOG_X,
    LOG_HEIGHT_X2_POS,
    LOG_HEIGHT_X2_NEG,
    LOGIT_X,
)


class ShapeType(StrEnum):
    """Transition aliases mapping legacy eponyms to the rune grammar (plus invalid sink)."""

    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    BIEXPONENTIAL = "biexponential"
    LOGISTIC = "logistic"
    HILL = "hill"
    SQRT = "sqrt"
    LOG = "log"
    PULSE = "pulse"
    INVALID = "invalid"


RUNE_TO_ALIAS: dict[RuneSpec, ShapeType] = {
    PLAIN_X: ShapeType.LINEAR,
    PLAIN_LOG_X: ShapeType.LOG,
    LOG_HEIGHT_X: ShapeType.EXPONENTIAL,
    LOG_HEIGHT_LOG_X: ShapeType.SQRT,
    LOG_HEIGHT_X2_POS: ShapeType.BIEXPONENTIAL,
    LOG_HEIGHT_X2_NEG: ShapeType.PULSE,
    LOGIT_X: ShapeType.LOGISTIC,
}

ALIAS_TO_RUNE: dict[ShapeType, RuneSpec] = {
    **{v: k for k, v in RUNE_TO_ALIAS.items()},
    ShapeType.HILL: LOGIT_X,
}

_STR_TO_RUNE: dict[str, RuneSpec] = {
    **{r.key: r for r in CONFERENCE_RUNES},
    **{alias.value: r for alias, r in ALIAS_TO_RUNE.items()},
    "power": LOG_HEIGHT_LOG_X,
    "log-logistic": LOGIT_X,
    "logit-log-x": LOGIT_X,
}

VALID_SHAPE_TYPES: tuple[ShapeType, ...] = tuple(RUNE_TO_ALIAS[r] for r in CONFERENCE_RUNES)


def resolve_rune(spec: RuneSpec | ShapeType | str) -> RuneSpec:
    """Resolve a ``RuneSpec``, legacy ``ShapeType``, rune key, or alias string to a ``RuneSpec``."""
    if isinstance(spec, RuneSpec):
        return spec
    if isinstance(spec, ShapeType):
        if spec not in ALIAS_TO_RUNE:
            raise ValueError(f"ShapeType {spec!r} is not in the conference rune set")
        return ALIAS_TO_RUNE[spec]
    key = spec.strip().lower()
    if key in _STR_TO_RUNE:
        return _STR_TO_RUNE[key]
    raise ValueError(f"Unknown rune or legacy shape alias: {spec!r}")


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
    """Normalized lower-left bounding box framing one rune episode."""

    rune: RuneSpec | None
    time_start: float
    time_end: float
    height_min: float
    height_max: float
    arc_start: float
    arc_end: float
    landmark_time: float | None = None
    valid: bool = True
    invalid_reason: InvalidReason | None = None

    @property
    def shape_type(self) -> ShapeType:
        """Legacy ShapeType alias for this box's rune (or INVALID when rune is None)."""
        if self.rune is None:
            return ShapeType.INVALID
        return RUNE_TO_ALIAS[self.rune]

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
        """Serialize FeatureBox using kebab-case keys."""
        return {
            "rune": self.rune.to_dict() if self.rune is not None else None,
            "type": str(self.rune) if self.rune is not None else str(ShapeType.INVALID),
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
        """Serialize ground-truth record using kebab-case keys."""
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
    target_rune: RuneSpec
    rune: RuneSpec | None
    valid: bool
    invalid_reason: InvalidReason | None
    trace: TraceData
    curve: Curve
    truth: TruthCurve
    target_box: FeatureBox
    box_metrics: dict[str, Any]

    @property
    def target_type(self) -> ShapeType:
        """Legacy ShapeType alias for target_rune."""
        return RUNE_TO_ALIAS[self.target_rune]

    @property
    def label(self) -> ShapeType:
        """Legacy ShapeType alias for rune (or INVALID when rune is None)."""
        if self.rune is None:
            return ShapeType.INVALID
        return RUNE_TO_ALIAS[self.rune]

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize generated training/eval example using kebab-case keys."""
        return {
            "id": self.sample_id,
            "target-rune": self.target_rune.to_dict(),
            "rune": self.rune.to_dict() if self.rune is not None else None,
            "target-type": str(self.target_rune),
            "label": str(self.rune) if self.rune is not None else str(ShapeType.INVALID),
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
