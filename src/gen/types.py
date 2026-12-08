"""Chart + Rune grammar and data structures for synthetic curve generation.

Three cleanly separated layers:

1. ``Chart`` — the 5 authoritative coordinate charts where 1-mode curves straighten into lines:
   ``plain``, ``log-x``, ``log-y``, ``log-log``, ``logit``.
2. ``Rune`` — a flat, total structural template ``Rune(chart, m, s, osc)`` with no null or
   conditional fields:
   - ``chart``: which of the 5 coordinate charts
   - ``m``: multiplier / component count (``1`` or ``2``)
   - ``s``: mode sign (``+1`` or ``-1``)
   - ``osc``: complex-eigenvalue oscillation flag (``False`` or ``True``)
3. ``RuneFit`` (in ``src.gen.labeler``) — a ``Rune`` plus its measured continuous ``size`` and
   ``shape`` parameters on a window of dots.

Legacy ``ShapeType`` eponyms remain as transition aliases for downstream code until migrated.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from lib.curve.builder import Curve
from lib.types import FloatArray, TraceData


class Chart(StrEnum):
    """The 5 authoritative linearizing coordinate charts."""

    PLAIN = "plain"
    LOG_X = "log-x"
    LOG_Y = "log-y"
    LOG_LOG = "log-log"
    LOGIT = "logit"


@dataclass(frozen=True, slots=True)
class Rune:
    """Flat, total rune struct: one chart plus explicit structural modifiers (m, s, osc)."""

    chart: Chart
    m: int = 1
    s: int = 1
    osc: bool = False

    def __post_init__(self) -> None:
        if self.m not in (1, 2):
            raise ValueError(f"m must be 1 or 2, got {self.m}")
        if self.s not in (-1, 1):
            raise ValueError(f"s must be +1 or -1, got {self.s}")
        if not isinstance(self.osc, bool):
            raise ValueError(f"osc must be bool, got {self.osc!r}")

    @property
    def key(self) -> str:
        """Canonical kebab-case identifier for this rune."""
        if self.osc:
            return f"{self.chart.value}-m{self.m}-osc"
        if self.m == 2:
            tag = "pos" if self.s > 0 else "neg"
            return f"{self.chart.value}-m2-{tag}"
        return self.chart.value

    def __str__(self) -> str:
        return self.key

    def to_dict(self) -> dict[str, Any]:
        """Serialize rune using kebab-case keys."""
        return {
            "key": self.key,
            "chart": str(self.chart),
            "m": self.m,
            "s": self.s,
            "osc": self.osc,
        }


# The 8 active runes built from the 5 charts (complete 1st/2nd-order analytic basis).
PLAIN = Rune(Chart.PLAIN, m=1, s=1, osc=False)
LOG_X = Rune(Chart.LOG_X, m=1, s=1, osc=False)
LOG_LOG = Rune(Chart.LOG_LOG, m=1, s=1, osc=False)
LOG_Y = Rune(Chart.LOG_Y, m=1, s=1, osc=False)
LOG_Y_SUM = Rune(Chart.LOG_Y, m=2, s=1, osc=False)
LOG_Y_DIFF = Rune(Chart.LOG_Y, m=2, s=-1, osc=False)
LOG_Y_OSC = Rune(Chart.LOG_Y, m=2, s=1, osc=True)
LOGIT = Rune(Chart.LOGIT, m=1, s=1, osc=False)

RUNES: tuple[Rune, ...] = (
    PLAIN,
    LOG_X,
    LOG_LOG,
    LOG_Y,
    LOG_Y_SUM,
    LOG_Y_DIFF,
    LOG_Y_OSC,
    LOGIT,
)


class ShapeType(StrEnum):
    """Transition aliases mapping legacy eponyms to RUNES (plus invalid sink)."""

    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    BIEXPONENTIAL = "biexponential"
    LOGISTIC = "logistic"
    HILL = "hill"
    SQRT = "sqrt"
    LOG = "log"
    PULSE = "pulse"
    WAVE = "wave"
    INVALID = "invalid"


RUNE_TO_ALIAS: dict[Rune, ShapeType] = {
    PLAIN: ShapeType.LINEAR,
    LOG_X: ShapeType.LOG,
    LOG_LOG: ShapeType.SQRT,
    LOG_Y: ShapeType.EXPONENTIAL,
    LOG_Y_SUM: ShapeType.BIEXPONENTIAL,
    LOG_Y_DIFF: ShapeType.PULSE,
    LOG_Y_OSC: ShapeType.WAVE,
    LOGIT: ShapeType.LOGISTIC,
}

ALIAS_TO_RUNE: dict[ShapeType, Rune] = {
    **{v: k for k, v in RUNE_TO_ALIAS.items()},
    ShapeType.HILL: LOGIT,
}

_STR_TO_RUNE: dict[str, Rune] = {
    **{r.key: r for r in RUNES},
    **{alias.value: r for alias, r in ALIAS_TO_RUNE.items()},
    "line": PLAIN,
    "power": LOG_LOG,
    "log-height": LOG_Y,
    "log-height-log-x": LOG_LOG,
    "log-height-2-pos": LOG_Y_SUM,
    "log-height-2-neg": LOG_Y_DIFF,
    "plain-log-x": LOG_X,
    "log-logistic": LOGIT,
    "logit-log-x": LOGIT,
    "sigmoid": LOGIT,
    "osc": LOG_Y_OSC,
    "damped-wave": LOG_Y_OSC,
}

VALID_SHAPE_TYPES: tuple[ShapeType, ...] = tuple(RUNE_TO_ALIAS[r] for r in RUNES)


def resolve_rune(spec: Rune | ShapeType | str) -> Rune:
    """Resolve a ``Rune``, legacy ``ShapeType``, rune key, or alias string to a ``Rune``."""
    if isinstance(spec, Rune):
        return spec
    if isinstance(spec, ShapeType):
        if spec not in ALIAS_TO_RUNE:
            raise ValueError(f"ShapeType {spec!r} is not in RUNES")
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

    rune: Rune | None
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
    target_rune: Rune
    rune: Rune | None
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
