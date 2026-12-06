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


# Physical Tracer units (docs/training_design_notes.md sections 5-6). The canonical arena
# (tau by time span, u = y / y_max) supplies the only length: 1 = the arena unit.
# Speed is measured in cruise units, so the grip budget is cruise^2 / arena unit = 1, and
# every load below is a fraction of that budget (mu divides out in the gentle, linear regime).
_ARENA_UNIT = 1.0
_CRUISE = 1.0
_GRIP = _CRUISE * _CRUISE / _ARENA_UNIT
# Maximally flat (Butterworth) second-order response: the standard damping for instruments.
_CABIN_DAMPING = 1.0 / math.sqrt(2.0)
# Cabin natural frequency: heading rate of a one-arena-unit bend taken at cruise speed.
_CABIN_OMEGA = _CRUISE / _ARENA_UNIT


def run_tracer(
    distance: FloatArray,
    heading: FloatArray,
    bend: FloatArray,
) -> dict[str, FloatArray]:
    """Ride one point Tracer along the path in arena units and read it from three views (XYZ).

    Speed (one profile for all views): quasi-steady-state point-mass speed profile with a
    friction circle. Braking and cornering share one grip budget, so with
    a_N = v^2 kappa and a_T = v dv/ds every point keeps a_T^2 + a_N^2 <= grip:

    * corner limit: v_max = min(cruise, sqrt(grip / |kappa|)), so a bend of one arena unit is
      taken at full speed and anything sharper is taken slower;
    * forward pass accelerates out of bends, backward pass brakes before them (the Tracer sees
      the whole road), each with whatever grip the corner leaves: sqrt(grip^2 - a_N^2).

    Views (the drawn curve lies in X-Y; each view is that curve rotated 90 degrees in space):

    * Front / train, gravity along Z: ``braking`` (a_T), ``side_force`` (a_N), their rates.
      In the linear regime the idealized sway is proportional to ``side_force``.
    * Top / roller coaster, gravity along -Y: its felt load is cos(heading) plus mu times the
      bend load, a pointwise mix of existing channels, so it adds no separate channel.
    * Bottom / cable car, gravity along -Y: carriage on the rail, string, hanging cabin. Small
      angle (linear) pendulum on the moving pivot, Butterworth-damped, natural frequency set
      by the arena unit. ``swing`` is the cabin's wobble around its quasi-static lean, in
      grip units (the lean itself is the pointwise term -a_x).
    """
    ds = float(distance[1] - distance[0])
    abs_bend = np.abs(bend)

    v_max = np.where(
        abs_bend * _CRUISE * _CRUISE > _GRIP,
        np.sqrt(_GRIP / np.maximum(abs_bend, 1e-300)),
        _CRUISE,
    )

    v2_max = v_max * v_max
    v2_fwd = _grip_pass(v2_max, abs_bend, ds)
    v2_bwd = _grip_pass(v2_max[::-1], abs_bend[::-1], ds)[::-1]
    speed = np.sqrt(np.minimum(v2_fwd, v2_bwd))
    ride_time = np.concatenate([[0.0], np.cumsum(ds * 0.5 * (1.0 / speed[1:] + 1.0 / speed[:-1]))])

    # Front / train: loads as fractions of the grip budget.
    # v dv/ds = d(v^2/2)/ds; first-order edges keep every value an in-budget segment average.
    braking = 0.5 * np.gradient(speed * speed, ds, edge_order=1) / _GRIP
    brake_jerk = np.gradient(braking, ds, edge_order=2)
    side_force = (speed * speed) * bend / _GRIP
    side_jerk = np.gradient(side_force, ds, edge_order=2)

    # Bottom / cable car: horizontal (X) pivot acceleration drives the hanging cabin.
    pivot_x = braking * np.cos(heading) - side_force * np.sin(heading)
    swing = _ride_cabin(ride_time, pivot_x)

    return {
        "speed": speed,
        "speed_limit": v_max,
        "ride_time": ride_time,
        "braking": braking,
        "brake_jerk": brake_jerk,
        "side_force": side_force,
        "side_jerk": side_jerk,
        "swing": swing,
    }


def _grip_pass(v2_max: FloatArray, abs_bend: FloatArray, ds: float) -> FloatArray:
    """One sweep of the speed envelope where each step obeys the grip budget at both ends.

    For the step i -> i+1 the speed-squared gain is limited by 2 ds times the smaller of the
    longitudinal grip left at either end, sqrt(grip^2 - (v^2 kappa)^2). The end value appears
    on both sides, so it is found by bisection (the gain grows and the budget shrinks with it).
    """

    def budget(v2: float, k: float) -> float:
        a_n = v2 * k
        return math.sqrt(max(0.0, _GRIP * _GRIP - a_n * a_n))

    n = v2_max.size
    v2 = np.empty(n, dtype=np.float64)
    v2[0] = v2_max[0]
    for i in range(1, n):
        start = float(v2[i - 1])
        b_start = budget(start, float(abs_bend[i - 1]))
        k_end = float(abs_bend[i])

        def ok(
            x: float, start: float = start, b_start: float = b_start, k_end: float = k_end
        ) -> bool:
            return x - start <= 2.0 * ds * min(b_start, budget(x, k_end))

        hi = float(v2_max[i])
        if ok(hi):
            v2[i] = hi
            continue
        lo = min(start, hi)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                lo = mid
            else:
                hi = mid
        v2[i] = lo
    return v2


def _ride_cabin(ride_time: FloatArray, pivot_x: FloatArray) -> FloatArray:
    """Linear hanging cabin: phi'' + 2 zeta w phi' + w^2 (phi + a_x) = 0; returns phi + a_x.

    phi is the cabin angle divided by mu (grip units); -a_x is its quasi-static lean, so the
    returned value is the wobble around that lean. Starts at rest in its lean.
    """
    w = _CABIN_OMEGA
    zeta = _CABIN_DAMPING
    if ride_time[-1] <= ride_time[0] or not np.any(pivot_x):
        return np.zeros_like(pivot_x)

    def rhs(t: float, y: FloatArray) -> list[float]:
        ax = float(np.interp(t, ride_time, pivot_x))
        return [float(y[1]), -w * w * (float(y[0]) + ax) - 2.0 * zeta * w * float(y[1])]

    sol = solve_ivp(
        rhs,
        (float(ride_time[0]), float(ride_time[-1])),
        [-float(pivot_x[0]), 0.0],
        t_eval=ride_time,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=float(np.min(np.diff(ride_time))) if ride_time.size > 1 else np.inf,
    )
    if not sol.success or sol.y.shape[1] != ride_time.size:
        raise RuntimeError(f"cabin integration failed: {sol.message}")
    return sol.y[0] + pivot_x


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
