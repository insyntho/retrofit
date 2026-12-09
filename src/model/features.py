"""Stage-I feature extraction for ObjectMoE: lenses + rollercoaster + gondola, string only.

The input is a ``TautString`` (a ``Curve`` is cut down to one on entry), so no channel can be
computed from the dots. ``obs_gap`` / ``obs_resid`` / noise / pin-count inputs were removed on
2026-12-09 (owner: "once you have the string, ignore the dots and whatever").
"""

import math

import numpy as np

from lib.curve.builder import Curve, build_curve
from lib.curve.geometry import compute_phase_lens, compute_signature
from lib.curve.taut import TautString, as_taut
from lib.types import TraceData

N_SAMPLES = 64
N_CURVE_CHANNELS = 10
N_CONTEXT_FEATURES = 12


def extract_curve_features(
    source: TautString | Curve,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (10, 64) arc-length channels and (12,) window context from the string.

    Channels (no Train, no global-spectrum leakage, nothing from the dots):
      0..4 : stable lenses — height, atan(slope), log_curve, atan(log_rate), asinh(stroke width)
      5..7 : rollercoaster — coaster_speed - 1, coaster_tan (-sin theta), asinh(coaster_norm)
      8..9 : 2-axis gondola — asinh(swing_x), asinh(swing_y)
    """
    curve = as_taut(source)
    s_all = curve.distance
    t_all = curve.time
    s_a = float(np.interp(tau_start, t_all, s_all))
    s_b = float(np.interp(tau_end, t_all, s_all))
    if s_b <= s_a + 1e-9:
        s_a, s_b = float(s_all[0]), float(s_all[-1])
    sq = np.linspace(s_a, s_b, N_SAMPLES, dtype=np.float64)
    tq = np.interp(sq, s_all, t_all)

    ride = curve.ride
    u_s = np.interp(sq, s_all, curve.height)
    sl_s = np.interp(sq, s_all, curve.slope)
    lc_s = np.interp(sq, s_all, curve.log_curve)
    lr_s = np.interp(sq, s_all, curve.log_rate)
    rul_s = np.interp(sq, ride.distance, ride.stroke_width)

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
            c_speed,
            c_tan,
            c_norm,
            g_x,
            g_y,
        ],
        axis=0,
    ).astype(np.float32)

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
            overshoot,
        ],
        dtype=np.float32,
    )
    return channels, context


def extract_window_features(
    source: TautString | Curve | TraceData,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (10, 64) curve channels and (12,) context from a string, Curve or TraceData."""
    curve = source if isinstance(source, (TautString, Curve)) else build_curve(source)
    return extract_curve_features(curve, tau_start=tau_start, tau_end=tau_end)
