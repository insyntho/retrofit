"""Core immutable data containers for Retrofit."""

from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class ScaleTransform:
    """Zero-preserving normalization between physical (t, y) and dimensionless (tau, u)."""

    t0: float
    t_span: float
    y_scale: float

    @overload
    def to_tau(self, t: float) -> float: ...

    @overload
    def to_tau(self, t: FloatArray) -> FloatArray: ...

    def to_tau(self, t: float | FloatArray) -> float | FloatArray:
        return (t - self.t0) / self.t_span

    @overload
    def to_t(self, tau: float) -> float: ...

    @overload
    def to_t(self, tau: FloatArray) -> FloatArray: ...

    def to_t(self, tau: float | FloatArray) -> float | FloatArray:
        return self.t0 + tau * self.t_span

    @overload
    def to_u(self, y: float) -> float: ...

    @overload
    def to_u(self, y: FloatArray) -> FloatArray: ...

    def to_u(self, y: float | FloatArray) -> float | FloatArray:
        return y / self.y_scale

    @overload
    def to_y(self, u: float) -> float: ...

    @overload
    def to_y(self, u: FloatArray) -> FloatArray: ...

    def to_y(self, u: float | FloatArray) -> float | FloatArray:
        return u * self.y_scale


@dataclass(frozen=True, slots=True)
class TraceData:
    """Validated sparse time-series measurement table."""

    t: FloatArray
    tau: FloatArray
    y_raw: FloatArray
    u_mean: FloatArray
    obs_counts: IntArray
    replicate_var: float | None
    scale: ScaleTransform
    output_name: str
    inputs: dict[str, FloatArray]


@dataclass(frozen=True, slots=True)
class BoxPrediction:
    """MoE Object prediction attached to a ruler feature window."""

    window_index: int
    tau_start: float
    tau_end: float
    top_object: str
    probability: float
    status: str = "type"


@dataclass(frozen=True, slots=True)
class CandidateFit:
    """Radau-verified ODE fit, AICc score, identifiability report, and Antimony model."""

    object_name: str
    param_names: tuple[str, ...]
    theta: FloatArray
    y_fit: FloatArray
    t_sim: FloatArray
    y_sim: FloatArray
    rss: float
    rmse: float
    nrmse: float
    chi2_nu: float
    aicc: float
    akaike_weight: float
    indistinguishable: bool
    sloppy_params: tuple[str, ...]
    antimony: str
    string_nrmse: float = 0.0


@dataclass(frozen=True, slots=True)
class Stage1Result:
    """Stage I (Retrofit) output: Dots -> Polyline -> Spline -> Ride -> Pull Taut -> Shape."""

    status: str
    curve: Any  # Curve (avoids circular import with lib.curve.builder)
    string_shape: Any  # StringShape from lib.runes
    box_predictions: tuple[BoxPrediction, ...]
    ranked_objects: tuple[str, ...]
    contenders: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Stage2Result:
    """Stage II (Retrofit-independent) output: pure ODE parameter optimization & verification."""

    status: str
    candidates: tuple[CandidateFit, ...]
    next_sample_t: float | None
    next_sample_reason: str


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Combined Stage I + Stage II discovery output."""

    status: str
    curve: Any  # Curve (avoids circular import with lib.curve.builder)
    box_predictions: tuple[BoxPrediction, ...]
    candidates: tuple[CandidateFit, ...]
    next_sample_t: float | None
    next_sample_reason: str
    string_shape: Any = None  # StringShape from lib.runes
