"""Compositional Chart + Rune grammar for synthetic curve generation and window labeling.

Three real domain concepts — no preset rune enums, no ``ShapeType``, no ``RuneFit``:

1. ``Chart`` — Savant's 5 linearizing coordinate planes (``plain``, ``log-x``, ``log-y``,
   ``log-log``, ``logit``), derived directly from a rune's ``(y, x)`` axes.
2. ``Rune(y, x, m, osc)`` — pure compositional shape constructor:
   - ``y``: vertical shape / envelope (``plain``, ``log``, ``logit``)
   - ``x``: horizontal clock / time warp (``plain``, ``log``)
   - ``m``: number of linearly superposed terms (``m >= 1``; signed weights are linear size,
     so no separate ``s`` flag is needed)
   - ``osc``: monotone (``False``) vs true oscillation with >= 1 full cycle (``True``)
   Multiple runes combine via ``+`` into a ``RuneCombo``; runes sharing ``(y, x)`` fall
   inside the same ``Chart``.
3. ``Object`` (in ``lib/objects/``) — a concrete parameterized curve or runnable Antimony ODE.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from lib.curve.builder import Curve
from lib.types import FloatArray, TraceData


class YAxis(StrEnum):
    """Vertical coordinate / amplitude-envelope axis of a Rune."""

    PLAIN = "plain"
    LOG = "log"
    LOGIT = "logit"


class XAxis(StrEnum):
    """Horizontal time-warp axis of a Rune."""

    PLAIN = "plain"
    LOG = "log"


class Chart(StrEnum):
    """Savant's 5 linearizing coordinate planes; runes and combos fall inside a chart."""

    PLAIN = "plain"
    LOG_X = "log-x"
    LOG_Y = "log-y"
    LOG_LOG = "log-log"
    LOGIT = "logit"


_YX_TO_CHART: dict[tuple[YAxis, XAxis], Chart] = {
    (YAxis.PLAIN, XAxis.PLAIN): Chart.PLAIN,
    (YAxis.PLAIN, XAxis.LOG): Chart.LOG_X,
    (YAxis.LOG, XAxis.PLAIN): Chart.LOG_Y,
    (YAxis.LOG, XAxis.LOG): Chart.LOG_LOG,
    (YAxis.LOGIT, XAxis.PLAIN): Chart.LOGIT,
    (YAxis.LOGIT, XAxis.LOG): Chart.LOGIT,
}


@dataclass(frozen=True, slots=True)
class Rune:
    """Pure compositional rune ``Rune(y, x, m, osc)`` — no preset catalog, no null fields."""

    y: YAxis
    x: XAxis = XAxis.PLAIN
    m: int = 1
    osc: bool = False

    def __post_init__(self) -> None:
        y_val = self.y if isinstance(self.y, YAxis) else YAxis(str(self.y).strip().lower())
        x_val = self.x if isinstance(self.x, XAxis) else XAxis(str(self.x).strip().lower())
        object.__setattr__(self, "y", y_val)
        object.__setattr__(self, "x", x_val)
        if isinstance(self.m, bool) or not isinstance(self.m, int) or self.m < 1:
            raise ValueError(f"m must be an int >= 1, got {self.m!r}")
        if not isinstance(self.osc, bool):
            raise ValueError(f"osc must be bool, got {self.osc!r}")

    @property
    def chart(self) -> Chart:
        """The Savant coordinate chart that this rune falls inside."""
        return _YX_TO_CHART[(self.y, self.x)]

    @property
    def key(self) -> str:
        """Canonical lossless string representation ``y:x:m<m>[:osc]``."""
        base = f"{self.y.value}:{self.x.value}:m{self.m}"
        return f"{base}:osc" if self.osc else base

    def __str__(self) -> str:
        return self.key

    def __add__(self, other: "Rune | RuneCombo") -> "Rune | RuneCombo":
        """Combine two runes; identical (y, x, osc) terms merge by summing ``m``."""
        if isinstance(other, Rune):
            if (self.y, self.x, self.osc) == (other.y, other.x, other.osc):
                return Rune(self.y, self.x, self.m + other.m, self.osc)
            return RuneCombo((self, other))
        if isinstance(other, RuneCombo):
            return RuneCombo((self, *other.terms))
        return NotImplemented

    @classmethod
    def parse(cls, text: str) -> "Rune":
        """Parse a canonical rune key ``y:x:m<m>[:osc]`` back into a ``Rune``."""
        parts = text.strip().lower().split(":")
        if len(parts) not in (3, 4) or not parts[2].startswith("m"):
            raise ValueError(f"Invalid rune key: {text!r}")
        y_ax = YAxis(parts[0])
        x_ax = XAxis(parts[1])
        m_val = int(parts[2][1:])
        if len(parts) == 4:
            if parts[3] != "osc":
                raise ValueError(f"Invalid rune modifier in key: {text!r}")
            osc_val = True
        else:
            osc_val = False
        return cls(y_ax, x_ax, m_val, osc_val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize rune using kebab-case keys."""
        return {
            "key": self.key,
            "chart": str(self.chart),
            "y": str(self.y),
            "x": str(self.x),
            "m": self.m,
            "osc": self.osc,
        }


@dataclass(frozen=True, slots=True)
class RuneCombo:
    """Linear combination of distinct runes (e.g. drift + oscillation, or multi-chart sum)."""

    terms: tuple[Rune, ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("RuneCombo requires at least one Rune term")
        merged: dict[tuple[YAxis, XAxis, bool], int] = {}
        for term in self.terms:
            k = (term.y, term.x, term.osc)
            merged[k] = merged.get(k, 0) + term.m
        canonical = tuple(
            Rune(y, x, m, osc)
            for (y, x, osc), m in sorted(
                merged.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value, kv[0][2])
            )
        )
        object.__setattr__(self, "terms", canonical)

    @property
    def charts(self) -> frozenset[Chart]:
        """All coordinate charts spanned by this combination."""
        return frozenset(r.chart for r in self.terms)

    @property
    def chart(self) -> Chart | None:
        """The single chart containing this combination, or None if it spans multiple charts."""
        cs = self.charts
        return next(iter(cs)) if len(cs) == 1 else None

    @property
    def key(self) -> str:
        return " + ".join(r.key for r in self.terms)

    def __str__(self) -> str:
        return self.key

    def __add__(self, other: "Rune | RuneCombo") -> "RuneCombo":
        if isinstance(other, Rune):
            return RuneCombo((*self.terms, other))
        if isinstance(other, RuneCombo):
            return RuneCombo((*self.terms, *other.terms))
        return NotImplemented

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "chart": str(self.chart) if self.chart is not None else None,
            "terms": [r.to_dict() for r in self.terms],
        }


def resolve_rune(spec: Rune | str) -> Rune:
    """Resolve a ``Rune`` or canonical rune key string ``y:x:m<m>[:osc]`` to a ``Rune``."""
    if isinstance(spec, Rune):
        return spec
    return Rune.parse(spec)


def is_nested_in(target: Rune, rival: Rune) -> bool:
    """Return True iff ``target`` is a mathematical boundary/special case of ``rival``.

    Derived directly from the partial order on ``(y, x, m, osc)`` — no hand-maintained
    preset table:

    - ``osc=False`` and ``osc=True`` never nest in each other (``osc=True`` enforces
      ``omega >= 2*pi``, >= 1 full cycle).
    - For ``osc=True``: constant envelope (``y=plain``, zeta=0) nests in exponential
      envelope (``y=log``, zeta>=0), and smaller ``m`` nests in larger ``m``.
    - For ``osc=False``:
      * ``(plain, plain, m=1)`` is the zero-curvature tangent limit of every smooth rune;
      * smaller ``m`` nests in larger ``m`` on the same ``(y, x)``;
      * ``x=plain`` nests in ``x=log`` for the same ``y`` (exp in power, logistic in Hill);
      * ``(plain, log, 1)`` nests in ``(log, log, 1)`` (power p -> 0);
      * ``(log, plain, 1)`` nests in ``y=logit`` (exponential tail of a sigmoid).
    """
    if target == rival or target.osc != rival.osc:
        return False

    if target.osc:
        if target.x != rival.x or target.m > rival.m:
            return False
        if target.y == rival.y:
            return target.m < rival.m
        return target.y is YAxis.PLAIN and rival.y is YAxis.LOG

    # Both non-oscillatory.
    if target == Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False):
        return True
    if target.y == rival.y and target.x == rival.x and target.m < rival.m:
        return True
    if (
        target.y == rival.y
        and target.x is XAxis.PLAIN
        and rival.x is XAxis.LOG
        and target.m <= rival.m
    ):
        return True
    if (
        target == Rune(YAxis.PLAIN, XAxis.LOG, 1, False)
        and rival.y is YAxis.LOG
        and rival.x is XAxis.LOG
    ):
        return True
    if target == Rune(YAxis.LOG, XAxis.PLAIN, 1, False) and rival.y is YAxis.LOGIT:
        return True
    return False


class SamplingStyle(StrEnum):
    """Timestamp distribution and replication regime for synthetic sampling."""

    UNIFORM_JITTER = "uniform-jitter"
    FRONT_LOADED = "front-loaded"
    CLUSTERED_GAP = "clustered-gap"
    REPLICATES = "replicates"


class InvalidReason(StrEnum):
    """Reason why a generated sample or feature box is tagged invalid."""

    OTHER_RUNE = "other-rune"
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

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize generated training/eval example using kebab-case keys."""
        return {
            "id": self.sample_id,
            "target-rune": self.target_rune.to_dict(),
            "rune": self.rune.to_dict() if self.rune is not None else None,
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
