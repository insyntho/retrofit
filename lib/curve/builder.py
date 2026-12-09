"""Canonical Curve container, PARAMETER_GLOSSARY, build_curve, and window descriptor extraction.

End-to-end string + Tracer construction for one normalized trace:
1. Estimate observation noise ``sigma`` (exact replicate SD, or uneven-grid local polynomial MAD).
2. Compute Talbot arc-length banking ``a`` so the arena has unit area and shortest curve length.
3. Build ONE C^2 cubic B-spline ``(spl_x, spl_y)`` in the banked arena:
   - ``denoise=True`` (default): Whittaker guide -> greedy vertical RDP knot order -> WLS cubic
     B-spline refit to *all* raw dots, selecting control-point count by exact Schwarz BIC.
   - ``denoise=False`` (stage-1 truth): direct clamped Schoenberg cubic B-spline on all dots.
4. Ride the spline with ``ride_path`` to obtain Rollercoaster, 2-axis Gondola, and TLS Ruler.
"""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lib.curve.geometry import (
    compute_frenet,
    compute_log_lens,
    compute_observation_overlay,
    compute_phase_lens,
    compute_signature,
    resample_arc_length,
)
from lib.curve.pen import check_flank_ceiling
from lib.curve.ride import Ride, ride_path
from lib.curve.string import build_string
from lib.curve.taut import TautString
from lib.types import FloatArray, TraceData

PARAMETER_GLOSSARY: dict[str, str] = {
    "frame": "Normalized (time, height) bounding frame anchored at lower-left origin (0, 0).",
    "banking": "Arc-length banking aspect a (Talbot 2011): geometry is measured in the squeezed "
    "frame (time / sqrt(a), height * sqrt(a)), same area, shortest data line.",
    "time": "Normalized time coordinate from start (0) to end (1).",
    "height": "Normalized response value scaled relative to observed peak amplitude.",
    "width": "Normalized time duration covered by a window or box.",
    "aspect": "Height span divided by time width (steepness scale).",
    "change": "Signed net vertical shift from window entry to exit.",
    "overshoot": "Peak excursion above the higher of entry and exit heights.",
    "length": "Total geometric Euclidean path length s across normalized (time, height).",
    "distance": "Cumulative arc length s along the path from 0 to length.",
    "progress": "Normalized arc distance s / length from 0 to 1.",
    "tangent": "Unit Frenet tangent vector (tx, ty) pointing forward along the path.",
    "slope": "Derivative d(height)/d(time) along the continuous path.",
    "heading": "Steering angle theta = arctan(slope) along arc length.",
    "turn": "Total signed angular turn delta_theta integrated over a window.",
    "bend": "Signed geometric curvature kappa = d(heading)/ds.",
    "inflection": "Normalized time where bend crosses zero cleanly between sustained lobes.",
    "ride": "Physical Tracer ride (Rollercoaster + 2-axis Gondola + TLS Ruler) on the B-spline.",
    "coaster-speed": "Top view (roller coaster): exact energy speed sqrt(1 + 2 * (y_max - y)).",
    "coaster-tan": "Top view (roller coaster): tangential gravity pull -sin(heading).",
    "coaster-norm": (
        "Top view (roller coaster): felt G-force cos(heading) + coaster_speed^2 * bend."
    ),
    "swing": "Bottom view (gondola): cabin wobble amplitude hypot(swing-x, swing-y).",
    "swing-x": "Bottom view (gondola): cabin angle off its rest (perpendicular to the track).",
    "swing-y": "Bottom view (gondola): cabin angular rate / omega (phase-plane partner).",
    "jerk-tan": "Rate of change of the coaster's along-track acceleration, in ride time.",
    "jerk-norm": "Rate of change of the coaster's felt G-force, in ride time.",
    "heat": "Cabin wobble loudness, ridden forward only (causal): how hard the ride is changing.",
    "polyline": "Step 2: straight-line linkage through the raw normalized dots (tau, u).",
    "ruler": "0th-derivative orthogonal Total-Least-Squares straight-ruler deviation along s "
    "(kept as a channel; no longer the stroke width).",
    "stroke-width": "sqrt(heat) along the pulled-taut string: the heatmap, drawn as ink.",
    "phase": "Phase portrait trajectory (height, slope) eliminating explicit time.",
    "phase-area": "Signed loop area enclosed in phase space (zero for 1-state autonomous ODEs).",
    "log-curve": "Log-space trajectory (time, ln(height)) straightening exponentials.",
    "log-rate": "Specific relative rate slope / height = d(ln(height))/d(time).",
    "bulge": "Depth-2 Chen signed chord-bulge / Levy area relative to the straight chord.",
    "skew": "Depth-3 Chen iterated integrals and normalized bulge center location.",
    "sample": "Raw observation anchors, residuals, unmeasured gaps, and replicate corridors.",
    "residual": "Signed vertical difference observed_height - curve_height at measured dots.",
    "gap": "Unmeasured normalized time width between neighboring raw dots.",
    "corridor": "Vertical replicate envelope [low, high] at each measured timestamp.",
    "noise": "Data-derived normalized observation noise sigma.",
}


@dataclass(frozen=True, slots=True)
class CurveConfig:
    """Configuration controlling the string builder (zero free physics or threshold constants)."""

    denoise: bool = True
    n_fine: int = 512
    n_arc: int = 128


@dataclass(frozen=True, slots=True)
class Curve:
    """Minimal shape-first path representation of a normalized time-series trace."""

    trace: TraceData
    config: CurveConfig
    ceiling_violation: float
    banking: float
    control_count: int
    control_time: FloatArray
    dropped_count: int
    rounding_error: float

    # Length & arc parameterization
    length: float
    ds: float
    distance: FloatArray
    progress: FloatArray

    # Frame coordinates & differential road geometry
    time: FloatArray
    height: FloatArray
    tangent_x: FloatArray
    tangent_y: FloatArray
    slope: FloatArray
    heading: FloatArray
    bend: FloatArray
    inflections: tuple[float, ...]

    # Tracer ride (Rollercoaster + 2-axis Gondola + TLS Ruler)
    ride: Ride

    # Phase, log, signature
    phase_area: float
    log_curve: FloatArray
    log_rate: FloatArray
    signature: dict[str, float]

    # Observation overlay
    noise: float
    sample_time: FloatArray
    sample_height: FloatArray
    sample_progress: FloatArray
    residual: FloatArray
    max_residual: float
    rmse: float
    gap: FloatArray
    max_gap: float
    corridor_low: FloatArray
    corridor_high: FloatArray

    @property
    def taut(self) -> "TautString":
        """The Stage-I view: the string and its ride only. The dots stay behind."""
        return TautString.from_curve(self)

    @property
    def taut_progress(self) -> FloatArray:
        """Step 5: pulled-taut coordinate ``s / L`` in ``[0, 1]``."""
        return self.progress

    @property
    def stroke_width(self) -> FloatArray:
        """Step 5: variable felt-tip stroke width on the pulled-taut string.

        Resampled onto this Curve's own arc grid (``progress``) so both pulled-taut
        coordinates are directly comparable.
        """
        return np.interp(self.progress, self.ride.progress, self.ride.stroke_width)

    def summary_dict(self) -> dict[str, Any]:
        """Return full-curve plain-English / thing-hyphen summary dictionary."""
        return extract_window_summary(self, 0.0, 1.0)

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize Curve metadata, full-curve descriptors, and optional dense series."""
        out: dict[str, Any] = {
            "ceiling-violation": round(self.ceiling_violation, 6),
            "banking": round(self.banking, 6),
            "control-count": self.control_count,
            "dropped-count": self.dropped_count,
            "rounding-error": round(self.rounding_error, 6),
            "summary": self.summary_dict(),
        }
        if include_series:
            rd = self.ride
            out["series"] = {
                "time": [round(float(x), 5) for x in self.time],
                "height": [round(float(x), 5) for x in self.height],
                "progress": [round(float(x), 5) for x in self.progress],
                "slope": [round(float(x), 4) for x in self.slope],
                "bend": [round(float(x), 4) for x in self.bend],
                "log-curve": [round(float(x), 4) for x in self.log_curve],
                "residual": [round(float(x), 5) for x in self.residual],
                "gap": [round(float(x), 5) for x in self.gap],
                "corridor-low": [round(float(x), 5) for x in self.corridor_low],
                "corridor-high": [round(float(x), 5) for x in self.corridor_high],
                "ride": {
                    "time": [round(float(x), 5) for x in rd.time],
                    "height": [round(float(x), 5) for x in rd.height],
                    "coaster-speed": [round(float(x), 4) for x in rd.coaster_speed],
                    "coaster-tan": [round(float(x), 4) for x in rd.coaster_tan],
                    "coaster-norm": [round(float(x), 4) for x in rd.coaster_norm],
                    "swing-x": [round(float(x), 4) for x in rd.swing_x],
                    "swing-y": [round(float(x), 4) for x in rd.swing_y],
                    "swing": [round(float(x), 4) for x in rd.swing],
                    "ruler": [round(float(x), 5) for x in rd.ruler],
                },
            }
        return out


def build_curve(trace: TraceData, *, config: CurveConfig | None = None) -> Curve:
    """Build a complete shape-first geometric Curve object from a TraceData table."""
    cfg = config if config is not None else CurveConfig()

    string = build_string(trace, denoise=cfg.denoise)
    noise = string.noise
    banking = string.banking
    kx, ky = 1.0 / math.sqrt(banking), math.sqrt(banking)
    spl_x, spl_y = string.spline_x, string.spline_y
    tau_ctrl, u_ctrl = string.kept_tau, string.kept_u

    qf = np.linspace(0.0, 1.0, cfg.n_fine, dtype=np.float64)
    x_fine = np.asarray(spl_x(qf), dtype=np.float64)
    x_fine[0] = float(tau_ctrl[0] * kx)
    x_fine[-1] = float(tau_ctrl[-1] * kx)
    y_fine = np.maximum(np.asarray(spl_y(qf), dtype=np.float64), 0.0)
    if not np.all(np.diff(x_fine) > 0.0):
        raise ValueError("Cubic B-spline produced non-monotonic time coordinate")

    ceiling_viol = check_flank_ceiling(trace.tau, trace.u_mean, x_fine / kx, y_fine / ky)
    length, ds, distance, x_s, y_s = resample_arc_length(x_fine, y_fine, n_arc=cfg.n_arc)
    tau_s, u_s = x_s / kx, y_s / ky
    progress = distance / length

    fren = compute_frenet(x_s, y_s, ds)
    fren["slope"] = fren["slope"] / banking
    fren["inflections"] = tuple(float(v) / kx for v in fren["inflections"])

    raw_ride = ride_path(spl_x, spl_y)
    ride = replace(raw_ride, time=raw_ride.time / kx, height=raw_ride.height / ky)

    log_data = compute_log_lens(u_s, fren["slope"])
    sig = compute_signature(tau_s, u_s)
    phase_area = compute_phase_lens(u_s, fren["slope"])
    overlay = compute_observation_overlay(trace, tau_s, u_s, distance)

    return Curve(
        trace=trace,
        config=cfg,
        ceiling_violation=float(ceiling_viol),
        banking=banking,
        control_count=int(tau_ctrl.size),
        control_time=np.asarray(tau_ctrl, dtype=np.float64),
        dropped_count=int(string.dropped_count),
        rounding_error=float(string.rounding_error),
        length=length,
        ds=ds,
        distance=distance,
        progress=progress,
        time=tau_s,
        height=u_s,
        tangent_x=fren["tx"],
        tangent_y=fren["ty"],
        slope=fren["slope"],
        heading=fren["heading"],
        bend=fren["bend"],
        inflections=fren["inflections"],
        ride=ride,
        phase_area=phase_area,
        log_curve=log_data["log_curve"],
        log_rate=log_data["log_rate"],
        signature=sig,
        noise=noise,
        sample_time=overlay["sample_time"],
        sample_height=overlay["sample_height"],
        sample_progress=overlay["sample_progress"],
        residual=overlay["residual"],
        max_residual=overlay["max_residual"],
        rmse=overlay["rmse"],
        gap=overlay["gap"],
        max_gap=overlay["max_gap"],
        corridor_low=overlay["corridor_low"],
        corridor_high=overlay["corridor_high"],
    )


def extract_window_summary(curve: Curve, time_start: float, time_end: float) -> dict[str, Any]:
    """Compute geometric and Tracer summary descriptors on ``[time_start, time_end]``."""
    t0 = float(min(time_start, time_end))
    t1 = float(max(time_start, time_end))
    mask = (curve.time >= t0 - 1e-9) & (curve.time <= t1 + 1e-9)
    idx = np.flatnonzero(mask)
    if idx.size < 2:
        mid = float(0.5 * (t0 + t1))
        nearest = int(np.argmin(np.abs(curve.time - mid)))
        i0 = max(0, min(nearest, curve.time.size - 2))
        i1 = i0 + 1
    else:
        i0, i1 = int(idx[0]), int(idx[-1])

    tw = curve.time[i0 : i1 + 1]
    uw = curve.height[i0 : i1 + 1]
    sw = curve.distance[i0 : i1 + 1]
    slw = curve.slope[i0 : i1 + 1]
    hw = curve.heading[i0 : i1 + 1]
    bw = curve.bend[i0 : i1 + 1]
    lcur = curve.log_curve[i0 : i1 + 1]
    lrat = curve.log_rate[i0 : i1 + 1]

    width = max(float(tw[-1] - tw[0]), 1e-9)
    h_min = float(np.min(uw))
    h_max = float(np.max(uw))
    h_span = float(h_max - h_min)
    arc_len = float(sw[-1] - sw[0])
    change = float(uw[-1] - uw[0])
    overshoot = float(h_max - max(float(uw[0]), float(uw[-1])))

    idx_pk_bend = int(np.argmax(np.abs(bw)))
    turn = float(np.trapezoid(bw, sw))
    in_inflect = [t for t in curve.inflections if tw[0] <= t <= tw[-1]]

    sig = compute_signature(tw, uw)
    phase_area = compute_phase_lens(uw, slw)

    obs_mask = (curve.sample_time >= tw[0] - 1e-9) & (curve.sample_time <= tw[-1] + 1e-9)
    n_pts = int(np.sum(obs_mask))
    res_win = curve.residual[obs_mask] if n_pts > 0 else np.array([0.0], dtype=np.float64)
    cor_span = (
        curve.corridor_high[obs_mask] - curve.corridor_low[obs_mask]
        if n_pts > 0
        else np.array([0.0], dtype=np.float64)
    )
    max_gap_win = float(np.max(np.diff(curve.sample_time[obs_mask]))) if n_pts >= 2 else width

    ride_blocks = _ride_window_blocks(curve.ride, float(tw[0]), float(tw[-1]))

    return {
        "frame": {
            "time-start": round(float(tw[0]), 5),
            "time-end": round(float(tw[-1]), 5),
            "height-min": round(h_min, 5),
            "height-max": round(h_max, 5),
            "width": round(width, 5),
            "height": round(h_span, 5),
            "aspect": round(h_span / width, 4),
            "change": round(change, 5),
            "overshoot": round(overshoot, 5),
        },
        "length": {
            "distance": round(arc_len, 5),
            "progress": round(arc_len / curve.length, 5),
            "total": round(curve.length, 5),
        },
        "tangent": {
            "entry-x": round(float(curve.tangent_x[i0]), 4),
            "entry-y": round(float(curve.tangent_y[i0]), 4),
            "exit-x": round(float(curve.tangent_x[i1]), 4),
            "exit-y": round(float(curve.tangent_y[i1]), 4),
        },
        "slope": {
            "entry": round(float(slw[0]), 4),
            "exit": round(float(slw[-1]), 4),
            "min": round(float(np.min(slw)), 4),
            "max": round(float(np.max(slw)), 4),
        },
        "heading": {
            "entry": round(float(hw[0]), 4),
            "exit": round(float(hw[-1]), 4),
            "turn": round(turn, 4),
        },
        "bend": {
            "peak": round(float(bw[idx_pk_bend]), 4),
            "peak-time": round(float(tw[idx_pk_bend]), 5),
            "inflection": [round(float(x), 5) for x in in_inflect],
        },
        **ride_blocks,
        "phase": {
            "phase-area": round(phase_area, 4),
        },
        "log-curve": {
            "min": round(float(np.min(lcur)), 4),
            "max": round(float(np.max(lcur)), 4),
            "log-rate-min": round(float(np.min(lrat)), 4),
            "log-rate-max": round(float(np.max(lrat)), 4),
        },
        "bulge": sig,
        "sample": {
            "count": n_pts,
            "residual-max": round(float(np.max(np.abs(res_win))), 5),
            "gap-max": round(max_gap_win, 5),
            "corridor-mean": round(float(np.mean(cor_span)), 5),
        },
        "noise": round(curve.noise, 5),
    }


def _ride_window_blocks(ride: Ride, t0: float, t1: float) -> dict[str, Any]:
    """Tracer readings over the nodes whose time lies in ``[t0, t1]``."""
    idx = np.flatnonzero((ride.time >= t0 - 1e-9) & (ride.time <= t1 + 1e-9))
    if idx.size == 0:
        idx = np.array([int(np.argmin(np.abs(ride.time - 0.5 * (t0 + t1))))])
    tw = ride.time[idx]
    csp = ride.coaster_speed[idx]
    ctn = ride.coaster_tan[idx]
    cnm = ride.coaster_norm[idx]
    swx = ride.swing_x[idx]
    swy = ride.swing_y[idx]
    swg = ride.swing[idx]
    rlw = ride.ruler[idx]
    return {
        "coaster-speed": {
            "min": round(float(np.min(csp)), 4),
            "max": round(float(np.max(csp)), 4),
        },
        "coaster-tan": {
            "min": round(float(np.min(ctn)), 4),
            "max": round(float(np.max(ctn)), 4),
        },
        "coaster-norm": {
            "min": round(float(np.min(cnm)), 4),
            "max": round(float(np.max(cnm)), 4),
        },
        "swing": {
            "peak": round(float(np.max(np.abs(swg))), 4),
            "peak-time": round(float(tw[int(np.argmax(np.abs(swg)))]), 5),
            "peak-x": round(float(swx[int(np.argmax(np.abs(swx)))]), 4),
            "peak-y": round(float(swy[int(np.argmax(np.abs(swy)))]), 4),
        },
        "ruler": {
            "peak": round(float(np.max(rlw)), 5),
            "peak-time": round(float(tw[int(np.argmax(rlw))]), 5),
            "segments": [
                [round(max(a, t0), 5), round(min(b, t1), 5)]
                for a, b in ride.hot_windows()
                if b > t0 and a < t1
            ],
        },
    }
