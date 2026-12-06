"""Canonical Curve container, PARAMETER_GLOSSARY, build_curve, and window descriptor extraction."""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from retrofit.curve.geometry import (
    compute_extrema_persistence,
    compute_frenet,
    compute_log_lens,
    compute_observation_overlay,
    compute_phase_lens,
    compute_scale_bend,
    compute_signature,
    compute_spectrum,
    detect_smoothness_class,
    resample_arc_length,
    talbot_aspect,
)
from retrofit.curve.pen import (
    PenKind,
    build_pen_path,
    check_flank_ceiling,
    estimate_noise,
    schoenberg_bspline_path,
    whittaker_smoother,
)
from retrofit.curve.ride import ExactPath, Ride, ride_path
from retrofit.types import FloatArray, TraceData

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
    "normal": "Unit Frenet normal vector (nx, ny) perpendicular and inward into a turn.",
    "slope": "Derivative d(height)/d(time) along the continuous path.",
    "heading": "Steering angle theta = arctan(slope) along arc length.",
    "turn": "Total signed angular turn delta_theta integrated over a window.",
    "bend": "Signed geometric curvature kappa = d(heading)/ds.",
    "inflection": "Normalized time where bend crosses zero cleanly between sustained lobes.",
    "bend-rate": "Spatial derivative d(bend)/ds measuring how abruptly corners tighten.",
    "smoothness": "Empirical continuity class: C-1 (jump), C0 (kink), C1 (elbow), or C-inf.",
    "ride": "Grid-free Tracer ride on the exact B-spline; breadcrumbs from Gustafsson steps.",
    "speed": "Tracer speed (cruise units); brakes before bends sharper than the arena unit.",
    "ride-time": "Tracer clock: elapsed time integral of ds / speed.",
    "braking": "Front view (train): tangential load d(speed^2 / 2)/ds, fraction of grip.",
    "side-force": "Front view (train): lateral load speed^2 * bend, fraction of grip (sway ~ it).",
    "swing": "Bottom view (cable car): hanging cabin angle, grip units (lean plus wobble).",
    "ruler": "0th-derivative orthogonal Total-Least-Squares straight-ruler deviation along s.",
    "heat": "Breadcrumb density the step controller asks for; mean 1 over the ride. Segments: "
    "features where a straight ruler fails to fit the curve (0th-derivative TLS ruler).",
    "phase": "Phase portrait trajectory (height, slope) eliminating explicit time.",
    "phase-area": "Signed loop area enclosed in phase space (zero for 1-state autonomous ODEs).",
    "log-curve": "Log-space trajectory (time, ln(height)) straightening exponentials.",
    "log-rate": "Specific relative rate slope / height = d(ln(height))/d(time).",
    "log-bend": "Geometric curvature of the log-space curve.",
    "bulge": "Depth-2 Chen signed chord-bulge / Levy area relative to the straight chord.",
    "skew": "Depth-3 Chen iterated integrals and normalized bulge center location.",
    "peak": "Local maxima along height ranked by topological prominence.",
    "prominence": "0D persistent homology vertical separation between extremum and merging saddle.",
    "scale-bend": "Curvature Scale Space across fine, medium, and coarse B-spline rounding.",
    "spectrum": "Lomb-Scargle periodogram power and cycle count on irregular timestamps.",
    "sample": "Raw observation anchors, residuals, unmeasured gaps, and replicate corridors.",
    "residual": "Signed vertical difference observed_height - curve_height at measured dots.",
    "gap": "Unmeasured normalized time width between neighboring raw dots.",
    "corridor": "Vertical replicate envelope [low, high] at each measured timestamp.",
    "noise": "Data-derived normalized observation noise sigma.",
}


@dataclass(frozen=True, slots=True)
class CurveConfig:
    """Configuration controlling the path builder (the Tracer has no free constants)."""

    pen: PenKind = PenKind.BSPLINE
    bspline_degree: int = 3
    bspline_refine: int = 0
    denoise: bool = True
    n_fine: int = 512
    n_arc: int = 128


@dataclass(frozen=True, slots=True)
class Curve:
    """Complete shape-first path representation of a normalized time-series trace."""

    trace: TraceData
    pen: PenKind
    config: CurveConfig
    ceiling_violation: float
    banking: float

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
    normal_x: FloatArray
    normal_y: FloatArray
    slope: FloatArray
    heading: FloatArray
    bend: FloatArray
    bend_rate: FloatArray
    inflections: tuple[float, ...]
    smoothness: str

    # Tracer ride (breadcrumbs; None when the path is only C1 and has no continuous bend)
    ride: Ride | None

    # Phase, log, signature, topology, scale-space, spectrum
    phase_area: float
    log_curve: FloatArray
    log_rate: FloatArray
    log_bend: FloatArray
    signature: dict[str, float]
    peaks: tuple[dict[str, float], ...]
    troughs: tuple[dict[str, float], ...]
    scale_bend: dict[str, FloatArray]
    spectrum: dict[str, float]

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

    def summary_dict(self) -> dict[str, Any]:
        """Return full-curve plain-English / thing-hyphen summary dictionary."""
        return extract_window_summary(self, 0.0, 1.0)

    def to_dict(self, *, include_series: bool = False) -> dict[str, Any]:
        """Serialize Curve metadata, full-curve descriptors, and optional dense series."""
        out: dict[str, Any] = {
            "pen": str(self.pen),
            "ceiling-violation": round(self.ceiling_violation, 6),
            "banking": round(self.banking, 6),
            "summary": self.summary_dict(),
        }
        if include_series:
            out["series"] = {
                "time": [round(float(x), 5) for x in self.time],
                "height": [round(float(x), 5) for x in self.height],
                "progress": [round(float(x), 5) for x in self.progress],
                "slope": [round(float(x), 4) for x in self.slope],
                "bend": [round(float(x), 4) for x in self.bend],
                "log-curve": [round(float(x), 4) for x in self.log_curve],
                "log-bend": [round(float(x), 4) for x in self.log_bend],
                "residual": [round(float(x), 5) for x in self.residual],
                "gap": [round(float(x), 5) for x in self.gap],
                "corridor-low": [round(float(x), 5) for x in self.corridor_low],
                "corridor-high": [round(float(x), 5) for x in self.corridor_high],
            }
            if self.ride is not None:
                rd = self.ride
                out["series"]["ride"] = {
                    "time": [round(float(x), 5) for x in rd.time],
                    "height": [round(float(x), 5) for x in rd.height],
                    "speed": [round(float(x), 4) for x in rd.speed],
                    "braking": [round(float(x), 4) for x in rd.braking],
                    "side-force": [round(float(x), 4) for x in rd.side_force],
                    "swing": [round(float(x), 4) for x in rd.swing],
                    "ride-time": [round(float(x), 4) for x in rd.ride_time],
                    "heat": [round(float(x), 4) for x in rd.heat],
                    "ruler": [round(float(x), 5) for x in rd.ruler],
                }
        return out


def build_curve(trace: TraceData, *, config: CurveConfig | None = None) -> Curve:
    """Build a complete shape-first geometric Curve object from a TraceData table."""
    cfg = config if config is not None else CurveConfig()
    noise = estimate_noise(trace.tau, trace.u_mean, replicate_var=trace.replicate_var)

    if cfg.denoise:
        y_raw_2d = np.atleast_2d(np.asarray(trace.y_raw, dtype=np.float64).T).T
        counts = np.maximum(1, np.sum(np.isfinite(y_raw_2d), axis=1))
        u_ctrl, _ = whittaker_smoother(trace.tau, trace.u_mean, noise, counts=counts)
    else:
        u_ctrl = trace.u_mean

    # Geometry lives in the arc-length banked frame (same area, shortest denoised line); time and
    # height are reported back in the normalized frame so windows keep their meaning.
    banking = talbot_aspect(trace.tau, u_ctrl)
    kx, ky = 1.0 / math.sqrt(banking), math.sqrt(banking)
    bx, by = trace.tau * kx, u_ctrl * ky

    x_fine, y_fine = build_pen_path(
        bx,
        by,
        pen=cfg.pen,
        degree=cfg.bspline_degree,
        refine=cfg.bspline_refine,
        n_fine=cfg.n_fine,
    )
    ceiling_viol = check_flank_ceiling(trace.tau, u_ctrl, x_fine / kx, y_fine / ky)
    length, ds, distance, x_s, y_s = resample_arc_length(x_fine, y_fine, n_arc=cfg.n_arc)
    tau_s, u_s = x_s / kx, y_s / ky
    progress = distance / length

    fren = compute_frenet(x_s, y_s, ds)
    # Slope is reported as d(height)/d(time) in the normalized frame: dy/dx = a * du/dtau.
    fren["slope"] = fren["slope"] / banking
    fren["inflections"] = tuple(float(v) / kx for v in fren["inflections"])
    ride = None
    if cfg.pen == PenKind.BSPLINE and cfg.bspline_degree >= 3:
        spl_x, spl_y = schoenberg_bspline_path(
            bx,
            by,
            degree=cfg.bspline_degree,
            refine=cfg.bspline_refine,
            n_fine=cfg.n_fine,
            return_splines=True,
        )
        if int(spl_x.k) >= 3:
            raw = ride_path(ExactPath(spl_x, spl_y))
            ride = replace(raw, time=raw.time / kx, height=raw.height / ky)
    log_data = compute_log_lens(tau_s, u_s, fren["slope"])
    sig = compute_signature(tau_s, u_s)
    phase_area = compute_phase_lens(u_s, fren["slope"])
    peaks, troughs = compute_extrema_persistence(tau_s, u_s)
    smoothness = detect_smoothness_class(
        trace.tau,
        trace.u_mean,
        noise,
        fren["bend"],
        fren["bend_rate"],
    )
    scale_bend = compute_scale_bend(bx, by, x_s, n_arc=cfg.n_arc)
    spectrum = compute_spectrum(trace.tau, trace.u_mean)
    overlay = compute_observation_overlay(trace, tau_s, u_s, distance)

    return Curve(
        trace=trace,
        pen=cfg.pen,
        config=cfg,
        ceiling_violation=float(ceiling_viol),
        banking=banking,
        length=length,
        ds=ds,
        distance=distance,
        progress=progress,
        time=tau_s,
        height=u_s,
        tangent_x=fren["tx"],
        tangent_y=fren["ty"],
        normal_x=fren["nx"],
        normal_y=fren["ny"],
        slope=fren["slope"],
        heading=fren["heading"],
        bend=fren["bend"],
        bend_rate=fren["bend_rate"],
        inflections=fren["inflections"],
        smoothness=smoothness,
        ride=ride,
        phase_area=phase_area,
        log_curve=log_data["log_curve"],
        log_rate=log_data["log_rate"],
        log_bend=log_data["log_bend"],
        signature=sig,
        peaks=peaks,
        troughs=troughs,
        scale_bend=scale_bend,
        spectrum=spectrum,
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
    """Compute all 17 curve-definition summary parameters on [time_start, time_end]."""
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
    brw = curve.bend_rate[i0 : i1 + 1]
    lcur = curve.log_curve[i0 : i1 + 1]
    lrat = curve.log_rate[i0 : i1 + 1]
    lbd = curve.log_bend[i0 : i1 + 1]

    width = max(float(tw[-1] - tw[0]), 1e-9)
    h_min = float(np.min(uw))
    h_max = float(np.max(uw))
    h_span = float(h_max - h_min)
    arc_len = float(sw[-1] - sw[0])
    change = float(uw[-1] - uw[0])
    overshoot = float(h_max - max(float(uw[0]), float(uw[-1])))

    idx_pk_bend = int(np.argmax(np.abs(bw)))
    idx_pk_h = int(np.argmax(uw))
    turn = float(np.trapezoid(bw, sw))
    in_inflect = [t for t in curve.inflections if tw[0] <= t <= tw[-1]]

    sig = compute_signature(tw, uw)
    phase_area = compute_phase_lens(uw, slw)
    peaks, troughs = compute_extrema_persistence(tw, uw)
    top_prom = max(
        peaks[0]["prominence"] if peaks else 0.0,
        troughs[0]["prominence"] if troughs else 0.0,
    )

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
        "normal": {
            "entry-x": round(float(curve.normal_x[i0]), 4),
            "entry-y": round(float(curve.normal_y[i0]), 4),
            "exit-x": round(float(curve.normal_x[i1]), 4),
            "exit-y": round(float(curve.normal_y[i1]), 4),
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
        "bend-rate": {
            "max": round(float(np.max(np.abs(brw))), 4),
            "smoothness": curve.smoothness,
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
            "log-bend-max": round(float(np.max(np.abs(lbd))), 4),
        },
        "bulge": sig,
        "peak": {
            "time": round(float(tw[idx_pk_h]), 5),
            "height": round(float(uw[idx_pk_h]), 5),
            "prominence": round(top_prom, 5),
            "peak-count": len(peaks),
            "trough-count": len(troughs),
        },
        "scale-bend": {
            "fine": round(float(np.max(np.abs(curve.scale_bend["fine"][i0 : i1 + 1]))), 4),
            "medium": round(float(np.max(np.abs(curve.scale_bend["medium"][i0 : i1 + 1]))), 4),
            "coarse": round(float(np.max(np.abs(curve.scale_bend["coarse"][i0 : i1 + 1]))), 4),
        },
        "spectrum": {
            "power": round(float(curve.spectrum["power"]), 4),
            "cycles": round(float(curve.spectrum["cycles"]), 4),
        },
        "sample": {
            "count": n_pts,
            "residual-max": round(float(np.max(np.abs(res_win))), 5),
            "gap-max": round(max_gap_win, 5),
            "corridor-mean": round(float(np.mean(cor_span)), 5),
        },
        "noise": round(curve.noise, 5),
    }


def _ride_window_blocks(ride: Ride | None, t0: float, t1: float) -> dict[str, Any]:
    """Tracer readings over the breadcrumbs whose time lies in [t0, t1] (empty without a ride)."""
    if ride is None:
        return {}
    idx = np.flatnonzero((ride.time >= t0 - 1e-9) & (ride.time <= t1 + 1e-9))
    if idx.size == 0:
        idx = np.array([int(np.argmin(np.abs(ride.time - 0.5 * (t0 + t1))))])
    tw = ride.time[idx]
    spw = ride.speed[idx]
    bkw = ride.braking[idx]
    sfw = ride.side_force[idx]
    swg = ride.swing[idx]
    htw = ride.heat[idx]
    rlw = ride.ruler[idx]
    return {
        "speed": {
            "entry": round(float(spw[0]), 4),
            "exit": round(float(spw[-1]), 4),
            "min": round(float(np.min(spw)), 4),
            "min-time": round(float(tw[int(np.argmin(spw))]), 5),
        },
        "braking": {
            "min": round(float(np.min(bkw)), 4),
            "max": round(float(np.max(bkw)), 4),
        },
        "side-force": {
            "peak": round(float(sfw[int(np.argmax(np.abs(sfw)))]), 4),
        },
        "swing": {
            "peak": round(float(np.max(np.abs(swg))), 4),
            "peak-time": round(float(tw[int(np.argmax(np.abs(swg)))]), 5),
        },
        "ruler": {
            "peak": round(float(np.max(rlw)), 5),
            "peak-time": round(float(tw[int(np.argmax(rlw))]), 5),
        },
        "heat": {
            "peak": round(float(np.max(htw)), 4),
            "peak-time": round(float(tw[int(np.argmax(htw))]), 5),
            "ride-time": round(float(ride.ride_time[idx[-1]] - ride.ride_time[idx[0]]), 4),
            "segments": [
                [round(max(a, t0), 5), round(min(b, t1), 5)]
                for a, b in ride.hot_windows()
                if b > t0 and a < t1
            ],
        },
    }
