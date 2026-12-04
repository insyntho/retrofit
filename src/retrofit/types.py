"""Core immutable data containers for Retrofit."""

from dataclasses import dataclass
from typing import overload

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
class Trajectory:
    """Continuous smoothed trajectory, derivatives, and calibrated uncertainty bands."""

    tau: FloatArray
    u: FloatArray
    du: FloatArray
    d2u: FloatArray
    sigma_u: FloatArray
    sigma_du: FloatArray
    sigma_d2u: FloatArray
    u_log: FloatArray
    d2u_log: FloatArray
    z_lin: FloatArray
    z_log: FloatArray
    noise_var: float
    roughness: float
    trace: TraceData


@dataclass(frozen=True, slots=True)
class Breadcrumb:
    """Adaptive step sample dropped by the line-follower car."""

    tau: float
    u: float
    step: float
    error: float


@dataclass(frozen=True, slots=True)
class Box:
    """Base 2D normalized bounding box on (tau, u)."""

    index: int
    tau_start: float
    tau_end: float
    u_min: float
    u_max: float

    @property
    def width(self) -> float:
        return self.tau_end - self.tau_start

    @property
    def height(self) -> float:
        return self.u_max - self.u_min


@dataclass(frozen=True, slots=True)
class Alpha(Box):
    """Non-overlapping episode box sliced in low-curvature gaps."""


@dataclass(frozen=True, slots=True)
class Theta(Box):
    """Composite transition or periodic motif envelope providing macro context."""

    alpha_index: int
    beta_indices: tuple[int, ...]
    is_periodic: bool = False
    cycle_count: int = 1


@dataclass(frozen=True, slots=True)
class Beta(Box):
    """Tight feature box localized directly on an angular bend or peak."""

    alpha_index: int
    theta_index: int
    u_start: float
    u_end: float
    tau_peak: float
    u_peak: float
    theta_in: float
    theta_out: float
    curvature_sign: int
    max_z_lin: float
    max_z_log: float


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Complete Stage 1 geometry output from the trajectory and car scanner."""

    trajectory: Trajectory
    breadcrumbs: tuple[Breadcrumb, ...]
    density: FloatArray
    alpha_cuts: tuple[float, ...]
    alphas: tuple[Alpha, ...]
    thetas: tuple[Theta, ...]
    betas: tuple[Beta, ...]


@dataclass(frozen=True, slots=True)
class BoxPrediction:
    """MoE Object prediction attached to an Alpha episode."""

    alpha_index: int
    top_object: str
    probability: float
    regime: str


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


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """End-to-end discovery output from scan, MoE proposal, and Radau verification."""

    status: str
    scan: ScanResult
    box_predictions: tuple[BoxPrediction, ...]
    regime_weights: dict[str, float]
    candidates: tuple[CandidateFit, ...]
    next_sample_t: float | None
    next_sample_reason: str
