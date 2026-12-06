"""Intrinsic arc-length geometry, Tracer kinematics, dynamical lenses, and observation overlay."""

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import lombscargle

from retrofit.curve.pen import PenKind, build_pen_path
from retrofit.types import FloatArray, TraceData


def resample_arc_length(
    tau_fine: FloatArray,
    u_fine: FloatArray,
    *,
    n_arc: int = 128,
) -> tuple[float, float, FloatArray, FloatArray, FloatArray]:
    """Reparameterize a continuous path uniformly by arc length s in [0, L]."""
    ds_fine = np.hypot(np.diff(tau_fine), np.diff(u_fine))
    s_fine = np.concatenate([[0.0], np.cumsum(ds_fine)])
    length = max(float(s_fine[-1]), 1e-9)

    distance = np.linspace(0.0, length, n_arc, dtype=np.float64)
    ds = float(distance[1] - distance[0])
    tau_s = np.interp(distance, s_fine, tau_fine)
    u_s = np.interp(distance, s_fine, u_fine)
    tau_s[0] = float(tau_fine[0])
    tau_s[-1] = float(tau_fine[-1])

    # Guard against numerical ties after interpolation without inventing non-monotonicity
    for i in range(1, tau_s.size):
        if tau_s[i] <= tau_s[i - 1]:
            tau_s[i] = min(1.0, tau_s[i - 1] + 1e-9)

    return length, ds, distance, tau_s, u_s


def find_inflections(
    tau: FloatArray,
    bend: FloatArray,
    *,
    min_side_bend: float = 0.5,
) -> tuple[float, ...]:
    """Return significant inflection times where curvature changes sign across sustained lobes."""
    clean = np.where(np.abs(bend) < 0.15, 0.0, bend)
    win = max(4, round(0.04 * clean.size))
    crossings: list[float] = []
    for i in range(clean.size - 1):
        if clean[i] * clean[i + 1] < 0.0:
            left_mag = float(np.max(np.abs(clean[max(0, i - win) : i + 1])))
            right_mag = float(np.max(np.abs(clean[i + 1 : min(clean.size, i + win + 2)])))
            if left_mag >= min_side_bend and right_mag >= min_side_bend:
                frac = abs(float(clean[i])) / (abs(float(clean[i])) + abs(float(clean[i + 1])))
                crossings.append(float(tau[i] + frac * (tau[i + 1] - tau[i])))
    return tuple(crossings)


def compute_frenet(tau_s: FloatArray, u_s: FloatArray, ds: float) -> dict[str, Any]:
    """Compute moving Frenet-Serret frame, slope, heading, bend (kappa), and bend-rate."""
    dtau_ds = np.gradient(tau_s, ds, edge_order=2)
    du_ds = np.gradient(u_s, ds, edge_order=2)
    norm_t = np.maximum(np.hypot(dtau_ds, du_ds), 1e-12)

    tx = dtau_ds / norm_t
    ty = du_ds / norm_t
    nx = -ty
    ny = tx

    slope = ty / np.maximum(tx, 1e-4)
    heading = np.unwrap(np.arctan2(ty, tx))
    bend = np.gradient(heading, ds, edge_order=2)
    bend_rate = np.gradient(bend, ds, edge_order=2)
    inflections = find_inflections(tau_s, bend)

    return {
        "tx": tx,
        "ty": ty,
        "nx": nx,
        "ny": ny,
        "slope": slope,
        "heading": heading,
        "bend": bend,
        "bend_rate": bend_rate,
        "inflections": inflections,
    }


def run_tracer(
    distance: FloatArray,
    height: FloatArray,
    heading: FloatArray,
    bend: FloatArray,
    *,
    gravity: float = 1.0,
    cruise_speed: float = 1.0,
    max_side_force: float = 0.1,
    max_accel: float = 0.1,
    max_brake: float = 0.1,
    swing_length: float = 0.05,
    swing_damping: float = 0.3,
) -> dict[str, FloatArray]:
    """Ride one point Tracer along the path at one speed, read from three orientations (XYZ).

    Speed (one profile, shared by all three vehicles): the ideal train of
    docs/curve_geometry_reference.md Lens 1. It cruises on straights, slows for bends so the
    side load v^2 |kappa| never exceeds ``max_side_force``, brakes *before* bends (backward
    pass, ``max_brake``) and accelerates out of them (forward pass, ``max_accel``). All loads
    are in units of ``gravity`` and must stay below it, so no reading can exceed about 1 g.

    The drawn curve lies in the X-Y plane (x = time, y = height). Each view is that curve
    rotated 90 degrees in space, so only the direction of gravity differs:

    * Front / train: runs *on* the line, gravity along Z (perpendicular to the drawing).
      Readings: ``braking`` = v dv/ds, ``brake_jerk``, ``side_force`` = v^2 kappa,
      ``side_jerk``, and the idealized no-wobble ``sway`` = atan(side_force / g).
    * Top / roller coaster: runs on *top* of the line, gravity along -Y.
      Reading: ``felt_weight`` = v^2 kappa + g cos(theta), the specific force normal to the track.
    * Bottom / cable car: hangs *below* the line, gravity along -Y. Reading: ``swing``, a damped
      pendulum of length ``swing_length`` on the moving pivot, as its angle away from rest.
      Because every load stays below g, the felt force stays within arcsin(a_max / g) of
      straight down, so the pendulum cannot go over the top.
    """
    a_max = math.hypot(max_side_force, max(max_accel, max_brake))
    if min(gravity, cruise_speed, max_side_force, max_accel, max_brake, swing_length) <= 0.0:
        raise ValueError("tracer constants must be > 0")
    if a_max >= gravity:
        raise ValueError("combined side and brake/accel load must stay below gravity")
    if swing_damping < 0.0:
        raise ValueError("swing_damping must be >= 0")
    n = distance.size
    ds = float(distance[1] - distance[0])
    g = float(gravity)

    # One speed: corner ceiling (v^2 |kappa| < max_side_force), then the inertia envelope.
    v_max = cruise_speed / np.power(
        1.0 + np.power((cruise_speed * cruise_speed * np.abs(bend)) / max_side_force, 2.0),
        0.25,
    )
    v_fwd = np.empty(n, dtype=np.float64)
    v_fwd[0] = v_max[0]
    for i in range(1, n):
        v_fwd[i] = min(float(v_max[i]), math.sqrt(v_fwd[i - 1] ** 2 + 2.0 * max_accel * ds))
    v_bwd = np.empty(n, dtype=np.float64)
    v_bwd[-1] = v_max[-1]
    for i in range(n - 2, -1, -1):
        v_bwd[i] = min(float(v_max[i]), math.sqrt(v_bwd[i + 1] ** 2 + 2.0 * max_brake * ds))
    speed = np.minimum(v_fwd, v_bwd)
    ride_time = np.concatenate([[0.0], np.cumsum(ds * 0.5 * (1.0 / speed[1:] + 1.0 / speed[:-1]))])

    # Front / train (gravity along Z).
    braking = speed * np.gradient(speed, ds, edge_order=2)
    brake_jerk = np.gradient(braking, ds, edge_order=2)
    side_force = (speed * speed) * bend
    side_jerk = np.gradient(side_force, ds, edge_order=2)
    sway = np.arctan2(side_force, g)

    # Top / roller coaster (gravity along -Y): specific force along the track's left normal.
    felt_weight = side_force + g * np.cos(heading)
    felt_weight_rate = np.gradient(felt_weight, ds, edge_order=2)

    # Bottom / cable car (gravity along -Y): pendulum on the moving pivot.
    # Specific force f = a - g_vec with g_vec = (0, -g); the bob rests along -f.
    tx, ty = np.cos(heading), np.sin(heading)
    nx, ny = -ty, tx
    fx = braking * tx + side_force * nx
    fy = braking * ty + side_force * ny + g
    rest = np.arctan2(-fx, fy)
    swing = _ride_pendulum(ride_time, fx, fy, rest, swing_length, swing_damping, g)

    return {
        "speed": speed,
        "speed_limit": v_max,
        "ride_time": ride_time,
        "braking": braking,
        "brake_jerk": brake_jerk,
        "side_force": side_force,
        "side_jerk": side_jerk,
        "sway": sway,
        "felt_weight": felt_weight,
        "felt_weight_rate": felt_weight_rate,
        "swing": swing,
    }


def _ride_pendulum(
    ride_time: FloatArray,
    fx: FloatArray,
    fy: FloatArray,
    rest: FloatArray,
    length: float,
    damping_ratio: float,
    gravity: float,
) -> FloatArray:
    """Integrate L a'' = -fx cos a - fy sin a - 2 zeta w0 L a' and return a - rest (wrapped)."""
    omega0 = math.sqrt(gravity / length)
    c_damp = 2.0 * damping_ratio * omega0

    def rhs(t: float, y: FloatArray) -> list[float]:
        fxt = float(np.interp(t, ride_time, fx))
        fyt = float(np.interp(t, ride_time, fy))
        a, w = float(y[0]), float(y[1])
        return [w, -(fxt * math.cos(a) + fyt * math.sin(a)) / length - c_damp * w]

    sol = solve_ivp(
        rhs,
        (float(ride_time[0]), float(ride_time[-1])),
        [float(rest[0]), 0.0],
        t_eval=ride_time,
        method="LSODA",
        rtol=1e-6,
        atol=1e-8,
    )
    angle = sol.y[0] if sol.success and sol.y.shape[1] == ride_time.size else rest.copy()
    return np.angle(np.exp(1j * (angle - rest)))


def compute_log_lens(
    tau_s: FloatArray,
    u_s: FloatArray,
    slope: FloatArray,
) -> dict[str, FloatArray]:
    """Compute log-space trajectory (tau, ln u), specific rate, and geometric log curvature."""
    u_safe = np.maximum(u_s, 1e-4)
    log_curve = np.log(u_safe)
    log_rate = slope / u_safe

    dtau = np.gradient(tau_s, edge_order=2)
    dlog = np.gradient(log_curve, edge_order=2)
    ds_log = np.maximum(np.hypot(dtau, dlog), 1e-9)
    theta_log = np.unwrap(np.arctan2(dlog, dtau))
    log_bend = np.gradient(theta_log, edge_order=2) / ds_log

    return {
        "log_curve": log_curve,
        "log_rate": log_rate,
        "log_bend": log_bend,
    }


def compute_signature(x: FloatArray, y: FloatArray) -> dict[str, float]:
    """Compute Chen iterated-integral signature up to depth 3 using thing-hyphen keys."""
    if x.size < 2:
        return {
            "shift-x": 0.0,
            "shift-y": 0.0,
            "levy-area": 0.0,
            "bulge": 0.0,
            "skew-112": 0.0,
            "skew-121": 0.0,
            "skew-211": 0.0,
            "bulge-center": 0.5,
        }

    dx = np.diff(x)
    dy = np.diff(y)
    xm = 0.5 * (x[:-1] + x[1:]) - x[0]
    ym = 0.5 * (y[:-1] + y[1:]) - y[0]

    shift_x = float(x[-1] - x[0])
    shift_y = float(y[-1] - y[0])

    s2_xy = float(np.sum(xm * dy))
    s2_yx = float(np.sum(ym * dx))
    levy_area = 0.5 * (s2_xy - s2_yx)

    if abs(shift_x) > 1e-12:
        y_chord = y[0] + (shift_y / shift_x) * (x - x[0])
        bulge = float(np.trapezoid(y - y_chord, x))
        if abs(bulge) > 1e-12:
            bulge_center = float(
                np.clip(
                    np.trapezoid(((x - x[0]) / shift_x) * (y - y_chord), x) / bulge,
                    0.0,
                    1.0,
                )
            )
        else:
            bulge_center = 0.5
    else:
        bulge = 0.0
        bulge_center = 0.5

    ix = np.concatenate([[0.0], np.cumsum(dx)])
    iy = np.concatenate([[0.0], np.cumsum(dy)])
    ixy = np.concatenate([[0.0], np.cumsum(0.5 * (ix[:-1] + ix[1:]) * dy)])
    iyx = np.concatenate([[0.0], np.cumsum(0.5 * (iy[:-1] + iy[1:]) * dx)])

    skew_112 = float(np.sum(0.5 * (xm * xm) * dy))
    skew_121 = float(np.sum(0.5 * (ixy[:-1] + ixy[1:]) * dx))
    skew_211 = float(np.sum(0.5 * (iyx[:-1] + iyx[1:]) * dx))

    return {
        "shift-x": shift_x,
        "shift-y": shift_y,
        "levy-area": levy_area,
        "bulge": bulge,
        "skew-112": skew_112,
        "skew-121": skew_121,
        "skew-211": skew_211,
        "bulge-center": bulge_center,
    }


def compute_phase_lens(u_s: FloatArray, slope: FloatArray) -> float:
    """Compute signed enclosed area of the phase portrait (u, du/dtau)."""
    return float(compute_signature(u_s, slope)["levy-area"])


def compute_extrema_persistence(
    tau_s: FloatArray,
    u_s: FloatArray,
) -> tuple[tuple[dict[str, float], ...], tuple[dict[str, float], ...]]:
    """Compute 0D topological persistence (elder rule merge tree) for maxima and minima."""
    n = u_s.size
    if n < 3:
        return (), ()

    peaks: list[dict[str, float]] = []
    troughs: list[dict[str, float]] = []
    for i in range(n):
        is_left_le = i == 0 or u_s[i] >= u_s[i - 1]
        is_right_le = i == n - 1 or u_s[i] >= u_s[i + 1]
        is_left_ge = i == 0 or u_s[i] <= u_s[i - 1]
        is_right_ge = i == n - 1 or u_s[i] <= u_s[i + 1]

        if (i == 0 or i == n - 1 or u_s[i] > u_s[i - 1] or u_s[i] > u_s[i + 1]) and (
            is_left_le and is_right_le
        ):
            left_higher = np.flatnonzero(u_s[:i] > u_s[i])
            right_higher = np.flatnonzero(u_s[i + 1 :] > u_s[i])
            if left_higher.size == 0 and right_higher.size == 0:
                prom = float(u_s[i] - np.min(u_s))
            else:
                left_saddle = (
                    float(np.min(u_s[int(left_higher[-1]) : i + 1]))
                    if left_higher.size
                    else -math.inf
                )
                right_saddle = (
                    float(np.min(u_s[i : i + 1 + int(right_higher[0])]))
                    if right_higher.size
                    else -math.inf
                )
                prom = float(u_s[i] - max(left_saddle, right_saddle))
            peaks.append({"time": float(tau_s[i]), "height": float(u_s[i]), "prominence": prom})

        if (i == 0 or i == n - 1 or u_s[i] < u_s[i - 1] or u_s[i] < u_s[i + 1]) and (
            is_left_ge and is_right_ge
        ):
            left_lower = np.flatnonzero(u_s[:i] < u_s[i])
            right_lower = np.flatnonzero(u_s[i + 1 :] < u_s[i])
            if left_lower.size == 0 and right_lower.size == 0:
                prom = float(np.max(u_s) - u_s[i])
            else:
                left_saddle = (
                    float(np.max(u_s[int(left_lower[-1]) : i + 1])) if left_lower.size else math.inf
                )
                right_saddle = (
                    float(np.max(u_s[i : i + 1 + int(right_lower[0])]))
                    if right_lower.size
                    else math.inf
                )
                prom = float(min(left_saddle, right_saddle) - u_s[i])
            troughs.append({"time": float(tau_s[i]), "height": float(u_s[i]), "prominence": prom})

    peaks.sort(key=lambda item: (-item["prominence"], -item["height"]))
    troughs.sort(key=lambda item: (-item["prominence"], item["height"]))
    return tuple(peaks), tuple(troughs)


def detect_smoothness_class(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    noise_est: float,
    bend: FloatArray,
    bend_rate: FloatArray,
) -> str:
    """Classify empirical continuity signature (C-1 value jump, C0 kink, C1 elbow, or C-inf)."""
    if tau_obs.size >= 4:
        dt = np.diff(tau_obs)
        du = np.diff(u_obs)
        jump_thresh = max(6.0 * noise_est, 0.22)
        for i in range(du.size):
            if abs(float(du[i])) >= jump_thresh and float(dt[i]) <= 0.08:
                left_flat = i == 0 or abs(float(du[i - 1])) <= 0.35 * abs(float(du[i]))
                right_flat = i == du.size - 1 or abs(float(du[i + 1])) <= 0.35 * abs(float(du[i]))
                if left_flat and right_flat:
                    return "C-1"

        slopes = du / np.maximum(dt, 1e-6)
        max_jump = float(np.max(np.abs(np.diff(slopes))))
        if (
            max_jump >= max(8.0, 200.0 * noise_est)
            and float(np.max(np.abs(bend))) >= 30.0
            and float(np.max(np.abs(bend_rate))) > 500.0
        ):
            return "C0"

    if float(np.max(np.abs(bend_rate))) >= 2500.0 and float(np.max(np.abs(bend))) < 80.0:
        return "C1"
    return "C-inf"


def compute_scale_bend(
    tau_obs: FloatArray,
    u_obs: FloatArray,
    tau_ref: FloatArray,
    *,
    n_arc: int = 128,
) -> dict[str, FloatArray]:
    """Compute Schoenberg B-spline curvature across 3 rounding scales mapped onto tau_ref."""
    scales = (("fine", 2), ("medium", 1), ("coarse", 0))
    out: dict[str, FloatArray] = {}
    for name, ref in scales:
        tf, uf = build_pen_path(
            tau_obs,
            u_obs,
            pen=PenKind.BSPLINE,
            degree=3,
            refine=ref,
            n_fine=max(256, n_arc * 2),
        )
        _, ds_sc, _, ts, us = resample_arc_length(tf, uf, n_arc=n_arc)
        fren = compute_frenet(ts, us, ds_sc)
        out[name] = np.interp(tau_ref, ts, fren["bend"])
    return out


def compute_spectrum(tau_obs: FloatArray, u_obs: FloatArray) -> dict[str, float]:
    """Compute Lomb-Scargle periodogram directly on irregular timestamps."""
    if tau_obs.size < 6 or float(np.ptp(u_obs)) < 1e-8:
        return {"power": 0.0, "cycles": 0.0}

    max_cycles = max(2.0, min(8.0, 0.45 * float(tau_obs.size)))
    freqs = np.linspace(1.0, max_cycles, 256, dtype=np.float64)
    ang = 2.0 * np.pi * freqs
    u_centered = u_obs - float(np.mean(u_obs))
    power_arr = lombscargle(tau_obs, u_centered, ang, normalize=True)
    best_idx = int(np.argmax(power_arr))
    return {
        "power": float(np.clip(power_arr[best_idx], 0.0, 1.0)),
        "cycles": float(freqs[best_idx]),
    }


def compute_observation_overlay(
    trace: TraceData,
    tau_s: FloatArray,
    u_s: FloatArray,
    distance: FloatArray,
) -> dict[str, Any]:
    """Build observation overlay: progress, signed residuals, gaps, and replicate corridors."""
    length = max(float(distance[-1]), 1e-9)
    progress = distance / length

    sample_time = trace.tau
    sample_height = trace.u_mean
    sample_progress = np.interp(sample_time, tau_s, progress)
    path_at_obs = np.interp(sample_time, tau_s, u_s)
    residual = sample_height - path_at_obs

    idx_left = np.clip(
        np.searchsorted(sample_time, tau_s, side="right") - 1,
        0,
        sample_time.size - 2,
    )
    gap = sample_time[idx_left + 1] - sample_time[idx_left]

    u_reps = trace.scale.to_u(trace.y_raw)
    corridor_low = np.nanmin(u_reps, axis=1)
    corridor_high = np.nanmax(u_reps, axis=1)

    return {
        "sample_time": sample_time,
        "sample_height": sample_height,
        "sample_progress": sample_progress,
        "residual": residual,
        "max_residual": float(np.max(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "gap": gap,
        "max_gap": float(np.max(np.diff(sample_time))),
        "corridor_low": corridor_low,
        "corridor_high": corridor_high,
    }
