"""Minimal curve feature extraction (lenses + rollercoaster + 2-axis gondola) for ObjectMoE."""

import math

import numpy as np

from retrofit.curve.builder import Curve, build_curve
from retrofit.curve.geometry import compute_phase_lens, compute_signature
from retrofit.types import ScanResult, TraceData

N_SAMPLES = 64
N_CURVE_CHANNELS = 12
N_CONTEXT_FEATURES = 14


def extract_curve_features(
    curve: Curve,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (12, 64) arc-length channels and (14,) window context from a Curve.

    Channels (no Train, no global-spectrum leakage):
      0..6 : stable lenses — height, atan(slope), log_curve, atan(log_rate), asinh(ruler),
             obs_gap (distance to nearest real dot), obs_resid (signed dot residual)
      7..9 : rollercoaster — coaster_speed - 1, coaster_tan (-sin theta), asinh(coaster_norm)
      10..11: 2-axis gondola — asinh(swing_x), asinh(swing_y)
    """
    s_all = curve.distance
    t_all = curve.time
    s_a = float(np.interp(tau_start, t_all, s_all))
    s_b = float(np.interp(tau_end, t_all, s_all))
    if s_b <= s_a + 1e-9:
        s_a, s_b = float(s_all[0]), float(s_all[-1])
    sq = np.linspace(s_a, s_b, N_SAMPLES, dtype=np.float64)
    tq = np.interp(sq, s_all, t_all)

    st = curve.sample_time
    dist_s = np.min(np.abs(tq[:, None] - st[None, :]), axis=1)
    resid_s = np.interp(tq, st, curve.residual)

    ride = curve.ride
    u_s = np.interp(sq, s_all, curve.height)
    sl_s = np.interp(sq, s_all, curve.slope)
    lc_s = np.interp(sq, s_all, curve.log_curve)
    lr_s = np.interp(sq, s_all, curve.log_rate)
    rul_s = np.interp(sq, ride.distance, ride.ruler)

    c_speed = np.interp(sq, ride.distance, ride.coaster_speed) - 1.0
    c_tan = np.interp(sq, ride.distance, ride.coaster_tan)
    c_norm = np.arcsinh(np.interp(sq, ride.distance, ride.coaster_norm))
    g_x = np.arcsinh(np.interp(sq, ride.distance, ride.swing_x))
    g_y = np.arcsinh(np.interp(sq, ride.distance, ride.swing_y))

    channels = np.stack(
        [
            np.clip(u_s, 0.0, 1.5),
            np.arctan(sl_s) / (0.5 * math.pi),
            np.clip(lc_s / 5.0 + 1.0, -1.0, 1.5),
            np.arctan(lr_s) / (0.5 * math.pi),
            np.arcsinh(rul_s * 20.0),
            np.clip(dist_s * 10.0, 0.0, 1.0),
            np.clip(resid_s * 10.0, -2.0, 2.0),
            c_speed,
            c_tan,
            c_norm,
            g_x,
            g_y,
        ],
        axis=0,
    ).astype(np.float32)

    in_obs = (st >= tau_start - 1e-9) & (st <= tau_end + 1e-9)
    n_obs_w = int(np.sum(in_obs))
    sig = compute_signature(tq, u_s)
    phase_area = compute_phase_lens(u_s, sl_s)
    overshoot = float(np.max(u_s) - max(float(u_s[0]), float(u_s[-1])))

    context = np.array(
        [
            sig["shift-x"],
            sig["shift-y"],
            math.asinh(sig["levy-area"] * 4.0),
            math.asinh(sig["bulge"] * 4.0),
            math.asinh(sig["skew-112"] * 4.0),
            math.asinh(sig["skew-121"] * 4.0),
            math.asinh(sig["skew-211"] * 4.0),
            sig["bulge-center"],
            math.log(max(float(curve.banking), 1e-6)),
            float(curve.length),
            math.asinh(phase_area),
            min(float(curve.noise) * 10.0, 1.0),
            overshoot,
            min(n_obs_w / 25.0, 1.0),
        ],
        dtype=np.float32,
    )
    return channels, context


def infer_curve_regime(
    curve: Curve,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> int:
    """Infer geometric regime index (0..3) directly from a Curve window."""
    mask = (curve.time >= tau_start - 1e-9) & (curve.time <= tau_end + 1e-9)
    idx = np.flatnonzero(mask)
    if idx.size < 3:
        u = curve.height
        sl = curve.slope
        rul = curve.ride.ruler
    else:
        u = curve.height[idx]
        sl = curve.slope[idx]
        r_mask = (curve.ride.time >= tau_start - 1e-9) & (curve.ride.time <= tau_end + 1e-9)
        rul = curve.ride.ruler[r_mask] if np.any(r_mask) else curve.ride.ruler

    nonzero = np.where(np.abs(sl) > 1e-2, np.sign(sl), 0.0)
    clean = nonzero[nonzero != 0.0]
    n_extrema = int(np.sum(np.diff(clean) != 0.0)) if clean.size >= 2 else 0
    overshoot = float(np.max(u) - max(float(u[0]), float(u[-1])))
    in_inflect = [t for t in curve.inflections if tau_start <= t <= tau_end]

    if n_extrema >= 2:
        return 3
    if overshoot > 0.05 or len(in_inflect) >= 1:
        return 2
    if float(np.max(rul)) > 0.015:
        return 1
    return 0


def _ensure_curve(source: Curve | TraceData | ScanResult) -> Curve:
    if isinstance(source, Curve):
        return source
    if isinstance(source, ScanResult):
        return build_curve(source.trace)
    return build_curve(source)


def extract_window_features(
    source: Curve | TraceData | ScanResult,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (12, 64) curve channels and (14,) context from a Curve, TraceData, or ScanResult."""
    return extract_curve_features(_ensure_curve(source), tau_start=tau_start, tau_end=tau_end)


def infer_geometry_regime(
    source: Curve | TraceData | ScanResult,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> int:
    """Infer geometric regime index (0..3) from a Curve, TraceData, or ScanResult."""
    return infer_curve_regime(_ensure_curve(source), tau_start=tau_start, tau_end=tau_end)
