"""True 2D Vector Open-Space FK Growth + Pinned-Joint Tail-Bending IK Physics.

NO Bezier teleportation between dots. NO whole-curve fitting.

How an organism actually lives and grows across dots ``P_0, P_1, ..., P_{N-1}``
in dimensionless positive space ``(x, y) in [0, 1]^2``:

1. **Strict Causality:** At joint ``P_k``, the organism ONLY sees its already-grown
   body ``[P_0 .. P_k]`` behind it and the single next target dot ``P_{k+1}``
   via the 1D target vector ``T_k = P_{k+1} - P_k``. Dots ``P_{k+2}..P_{N-1}``
   do not exist until ``P_{k+1}`` is actually reached alive.
2. **Real 2D Vector Steering (FK):** The growing tip starts at ``P_k`` with real
   2D velocity direction vector ``v = (v_x, v_y)`` (``v_x > 0`` strictly) and
   turning momentum (curvature ``kappa``). At every continuous arc-length micro-step
   ``ds``, its NEAT Steering Brain senses pure 2D vector dot/cross projections
   against target vector ``r = P_{k+1} - p`` and 1D line ``T_k``, and outputs
   finite steering-wheel jerk ``u = d(kappa)/ds``. Roundness emerges by default
   from inertia; the organism CANNOT snap direction arbitrarily.
3. **Real Failure & Death:** If the growing head slams into ``y < 0``, flies off
   into space, or crosses ``x = tau_{k+1}`` outside the checkpoint gate around
   ``P_{k+1}``, **it dies right there** and never unlocks ``P_{k+2}``.
4. **Backward Tail-Bending IK:** Each time a new dot ``P_{k+1}`` is revealed at
   joint ``P_k``, the NEAT Neck/IK Brain chooses how much to rotate its launch
   vector ``v_k`` toward ``T_k`` (or fire a discrete ``C0`` hinge break). Any
   smooth neck twist propagates a damped counter-bending torque backward down
   all already-grown trails ``j = k - 1 -> ... -> 0``, flexing the grown paths
   elastically while keeping all reached joints ``P_0..P_k`` pinned in place.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hadron.gauge import GaugeSlice

VX_MIN: float = 0.015  # strict forward time: v_x >= 0.015 (~89.1 deg max climb/dive)
THETA_MAX: float = math.acos(VX_MIN)
KAPPA_MAX: float = 4.8  # max dimensionless curvature (rad per chord length L_k)
STEER_JERK_MAX: float = 16.0  # max steering wheel rate d(kappa*L)/d(s/L)
MICRO_STEPS_BASE: int = 16  # nominal arc-length steps per chord length L_k
MAX_MICRO_STEPS: int = 34  # cap if an organism spirals/stalls without crossing tau_{k+1}
GATE_RADIUS: float = 0.085  # checkpoint hit gate |y_cross - y_{k+1}| <= GATE_RADIUS
FLOOR_CRASH_Y: float = -0.008  # hard y < 0 floor crash threshold
CEIL_CRASH_Y: float = 1.65  # sky runaway death threshold
IK_TORQUE_EPS: float = 1e-3

SteerPolicy = Callable[[list[float]], list[float]]
IkPolicy = Callable[[list[float]], list[float]]

STEER_INPUT_NAMES: tuple[str, ...] = (
    "bias",
    "v_dot_r",
    "v_cross_r",
    "v_dot_T",
    "v_cross_T",
    "lat_off",
    "prog_T",
    "rem_dist",
    "kappa",
    "y_curr",
    "v_y",
    "prev_bend",
)
STEER_OUTPUT_NAMES: tuple[str, ...] = ("steer_jerk",)

IK_INPUT_NAMES: tuple[str, ...] = (
    "bias",
    "v_dot_T",
    "v_cross_T",
    "chord_bend",
    "zigzag",
    "log_dL",
    "y_curr",
    "y_next",
    "T_y",
    "has_tail",
)
IK_OUTPUT_NAMES: tuple[str, ...] = (
    "neck_turn",
    "ik_couple",
    "hinge_gate",
    "init_kappa",
)

N_STEER_IN: int = len(STEER_INPUT_NAMES)
N_STEER_OUT: int = len(STEER_OUTPUT_NAMES)
N_IK_IN: int = len(IK_INPUT_NAMES)
N_IK_OUT: int = len(IK_OUTPUT_NAMES)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _unit_from_angle(theta: float) -> tuple[float, float]:
    th = _clip(theta, -THETA_MAX, THETA_MAX)
    return math.cos(th), math.sin(th)


def _bend_span_trail(
    xs: list[float],
    ys: list[float],
    x0: float,
    x1: float,
    chord_len: float,
    theta0_old: float,
    dtheta0: float,
    theta1_old: float,
    dtheta1: float,
) -> tuple[list[float], float]:
    """Elastically bend an already-grown span trail while keeping endpoints P_j, P_{j+1} pinned.

    Uses the exact pinned-end Hermite beam modes ``h10(u) = u(1-u)^2`` and
    ``h11(u) = -u^2(1-u)`` scaled by ``chord_len * cos(theta) * sin(dtheta)``
    so joints stay strictly pinned (``Delta y(0) = Delta y(1) = 0``), strict
    forward time ``x_0 < x_1 < ...`` is untouched, and steep PK climbs never blow up.
    """
    dx = max(x1 - x0, 1e-12)
    c0 = math.cos(_clip(theta0_old, -THETA_MAX, THETA_MAX))
    c1 = math.cos(_clip(theta1_old, -THETA_MAX, THETA_MAX))
    amp0 = chord_len * c0 * math.sin(_clip(dtheta0, -1.2, 1.2))
    amp1 = chord_len * c1 * math.sin(_clip(dtheta1, -1.2, 1.2))

    # First check floor safety on trial deflection; damp smoothly if it would push into y < 0.
    new_ys = list(ys)
    min_y = float("inf")
    n_pts = len(xs)
    for i in range(n_pts):
        u = _clip((xs[i] - x0) / dx, 0.0, 1.0)
        omu = 1.0 - u
        dy = amp0 * (u * omu * omu) + amp1 * (-u * u * omu)
        yv = ys[i] + dy
        new_ys[i] = yv
        if yv < min_y:
            min_y = yv

    # Preserve exact pinned endpoints
    new_ys[0] = ys[0]
    new_ys[-1] = ys[-1]
    return new_ys, min_y


@dataclass
class GrowthFrame:
    """Snapshot of the living organism after attempting span ``k -> k + 1``."""

    step_idx: int  # target dot index k + 1
    reached: bool
    died_reason: str  # "" | "floor_crash" | "missed_gate" | "ceil_crash" | "stalled"
    # List of (xs, ys) for each grown span so far (final span may end in mid-air if dead!)
    span_xs: list[list[float]]
    span_ys: list[list[float]]
    hinged: list[bool]
    ik_deltas: list[float]  # IK angle twist applied to joints 0..k on this step
    death_pt: tuple[float, float] | None = None


@dataclass
class SpineResult:
    """Result of a causal dot-by-dot vector growth attempt across ``N`` dots."""

    taus: np.ndarray  # [N] all dot timestamps
    y_dots: np.ndarray  # [N] all dot heights
    xs: np.ndarray  # [P] actual grown continuous trail x-coords (stops where organism died!)
    ys: np.ndarray  # [P] actual grown continuous trail y-coords
    dots_reached: int  # number of targets P_1..P_{N-1} reached alive (0 .. N - 1)
    n_targets: int  # N - 1
    survived_all: bool
    died_reason: str  # "survived" | "floor_crash" | "missed_gate" | "ceil_crash" | "stalled"
    death_pt: tuple[float, float] | None
    partial_progress: float  # in [0, 1) progress toward the dot where it died
    miss_errors: list[float]  # gate miss error at each reached dot
    span_jerks: list[float]  # integrated u^2 ds per reached span
    span_inflections: list[int]  # curvature sign-flips per reached span
    hinged: np.ndarray  # [N] bool: True where C0 hinge fired
    y_min: float
    crash_l2: float
    total_inflections: int
    n_hinges: int
    frames: list[GrowthFrame] = field(default_factory=list)

    def eval(self, tau_q: float | np.ndarray, *, clamp_nonneg: bool = False) -> np.ndarray:
        """Evaluate the continuous grown trail ``y(tau_q)`` on its reached domain."""
        q = np.asarray(tau_q, dtype=np.float64)
        scalar = q.ndim == 0
        q_flat = np.atleast_1d(q).reshape(-1)
        if self.xs.size < 2:
            out = np.full_like(q_flat, float(self.y_dots[0]))
        else:
            out = np.interp(q_flat, self.xs, self.ys)
        if clamp_nonneg:
            out = np.maximum(out, 0.0)
        out = out.reshape(q.shape)
        return out[()] if scalar else out


def grow_spine(
    tau: np.ndarray,
    yn: np.ndarray,
    steer_policy: SteerPolicy,
    ik_policy: IkPolicy,
    *,
    origin_anchored: bool = False,
    gate_radius: float = GATE_RADIUS,
    record_frames: bool = False,
) -> SpineResult:
    """Grow a 2D vector-steered organism strictly dot-by-dot from P_0 toward P_{N-1}.

    At dot ``P_k`` the organism sees ONLY its grown body ``[P_0 .. P_k]`` and the
    single next dot ``P_{k+1}`` via the 1D line vector ``T_k = P_{k+1} - P_k``.
    If it crashes into ``y < 0`` or misses ``P_{k+1}``'s gate, it dies right there.
    """
    del origin_anchored  # reserved for interface compatibility; y_0 == 0 is sensed directly
    n = int(tau.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 dots, got {n}.")

    taus = np.asarray(tau, dtype=np.float64)
    y_dots = np.asarray(yn, dtype=np.float64)

    # Stored per-span grown trails (real open-space vector paths!)
    span_xs: list[list[float]] = []
    span_ys: list[list[float]] = []
    span_lens: list[float] = []
    span_T: list[tuple[float, float]] = []  # unit 1D target line vectors T_j
    theta_in: list[float] = [0.0] * n
    theta_out: list[float] = [0.0] * n
    hinged: list[bool] = [False] * n
    kappa_arr: float = 0.0  # inherited turning momentum across smooth joints!

    miss_errors: list[float] = []
    span_jerks: list[float] = []
    span_inflections: list[int] = []
    frames: list[GrowthFrame] = []

    dots_reached = 0
    died_reason = "survived"
    death_pt: tuple[float, float] | None = None
    partial_progress = 0.0

    # --- Causal Dot-by-Dot Growth Loop: k = 0 -> N - 2 ---
    for k in range(n - 1):
        px0 = float(taus[k])
        py0 = float(y_dots[k])
        tx = float(taus[k + 1])
        ty = float(y_dots[k + 1])

        # 1D Target Line Vector T_k = P_{k+1} - P_k
        dx_k = tx - px0
        dy_k = ty - py0
        len_k = max(math.hypot(dx_k, dy_k), 1e-8)
        Tx = dx_k / len_k
        Ty = dy_k / len_k
        phi_k = math.atan2(dy_k, dx_k)

        # Previous 1D vector(s) from [P_0 .. P_k]
        if k >= 1:
            Tpx, Tpy = span_T[k - 1]
            chord_bend = Tpx * Ty - Tpy * Tx  # 2D cross product T_{k-1} x T_k
            len_prev = span_lens[k - 1]
            log_dL = _clip(math.log((len_k + 1e-4) / (len_prev + 1e-4)) / 3.0, -1.0, 1.0)
            if k >= 2:
                Tp2x, Tp2y = span_T[k - 2]
                prev_chord_bend = Tp2x * Tpy - Tp2y * Tpx
                zigzag = math.tanh(8.0 * chord_bend * prev_chord_bend)
            else:
                zigzag = 0.0
            vx_arr, vy_arr = _unit_from_angle(theta_in[k])
        else:
            chord_bend = 0.0
            log_dL = 0.0
            zigzag = 0.0
            # Big Bang primitive at P_0: start aligned with 1D line T_0
            vx_arr, vy_arr = Tx, Ty
            theta_in[0] = phi_k

        # --- STEP 1: Neck Decision + Mandatory Newton-3rd-Law Backward IK Tail Bending ---
        v_dot_T_0 = vx_arr * Tx + vy_arr * Ty
        v_cross_T_0 = vx_arr * Ty - vy_arr * Tx
        ik_in = [
            1.0,
            v_dot_T_0,
            v_cross_T_0,
            chord_bend,
            zigzag,
            log_dL,
            py0,
            ty,
            Ty,
            1.0 if k >= 1 else 0.0,
        ]
        ik_out = ik_policy(ik_in)
        o_neck, o_ik, o_hinge, o_k0 = (
            float(ik_out[0]),
            float(ik_out[1]),
            float(ik_out[2]),
            float(ik_out[3]),
        )

        ik_deltas = [0.0] * (k + 1)
        old_th_k = theta_in[k]

        if k == 0:
            # Big Bang primitive: starts along 1D line T_0 (only P_0 and P_1 exist yet!)
            theta_out[0] = phi_k
            theta_in[0] = phi_k
            torque = 0.0
            kappa = _clip(1.4 * o_k0, -KAPPA_MAX, KAPPA_MAX)
        elif o_hinge > 0.55:
            # Discrete C0 Hinge Break: decouple head from tail (expensive — only for true corners!)
            hinged[k] = True
            blend_h = 0.72 + 0.28 * o_neck
            launch_th = _clip(old_th_k + blend_h * (phi_k - old_th_k), -THETA_MAX, THETA_MAX)
            theta_out[k] = launch_th
            torque = 0.0
            kappa = _clip(1.2 * o_k0, -KAPPA_MAX, KAPPA_MAX)
        else:
            # True Inertial Elastic Joint: CANNOT snap straight to T_k!
            # Capped to <= 0.56 of turn demand so velocity inertia naturally arches round curves!
            hinged[k] = False
            blend = 0.28 * (1.0 + o_neck)  # strictly in [0.0, 0.56]
            launch_th = _clip(old_th_k + blend * (phi_k - old_th_k), -THETA_MAX, THETA_MAX)
            theta_in[k] = launch_th
            theta_out[k] = launch_th
            torque = launch_th - old_th_k
            ik_deltas[k] = torque
            # Inherit arrival turning momentum (scaled by span length ratio) + gentle neck nudge
            len_ratio = _clip(len_k / max(span_lens[k - 1], 1e-4), 0.25, 3.0)
            kappa = _clip(0.55 * kappa_arr * len_ratio + 1.4 * o_k0, -KAPPA_MAX, KAPPA_MAX)

        # Mandatory Newton-3rd-law IK wave backward down already-grown tail j = k - 1 -> ... -> 0!
        if k >= 1 and abs(torque) > IK_TORQUE_EPS:
            c_base = 0.50 + 0.25 * o_ik  # strictly in [0.25, 0.75] (elastic beam ~ 0.5!)
            cur_torque = torque
            j = k - 1
            while j >= 0 and abs(cur_torque) > IK_TORQUE_EPS:
                dth_left = -c_base * cur_torque if not hinged[j] else 0.0
                old_left = theta_out[j]
                new_left = _clip(old_left + dth_left, -THETA_MAX, THETA_MAX)
                actual_left = new_left - old_left

                bent_ys, bent_min = _bend_span_trail(
                    span_xs[j],
                    span_ys[j],
                    float(taus[j]),
                    float(taus[j + 1]),
                    span_lens[j],
                    old_left,
                    actual_left,
                    theta_in[j + 1] - cur_torque,
                    cur_torque,
                )
                if bent_min < 0.0 and min(span_ys[j]) >= -1e-6:
                    bent_ys2, bent_min2 = _bend_span_trail(
                        span_xs[j],
                        span_ys[j],
                        float(taus[j]),
                        float(taus[j + 1]),
                        span_lens[j],
                        old_left,
                        0.35 * actual_left,
                        theta_in[j + 1] - cur_torque,
                        0.35 * cur_torque,
                    )
                    if bent_min2 >= -1e-4:
                        span_ys[j] = bent_ys2
                        actual_left *= 0.35
                        theta_out[j] = old_left + actual_left
                        ik_deltas[j] = actual_left
                    break

                span_ys[j] = bent_ys
                theta_out[j] = new_left
                ik_deltas[j] = actual_left

                if j == 0 or hinged[j]:
                    if j == 0:
                        theta_in[0] = new_left
                    break
                theta_in[j] = new_left
                cur_torque = actual_left
                j -= 1

        # --- STEP 2: Real Open-Space 2D Vector FK Drive from P_k toward P_{k+1} ---
        px, py = px0, py0
        vx, vy = _unit_from_angle(theta_out[k])

        ds = len_k / MICRO_STEPS_BASE
        ds_norm = 1.0 / MICRO_STEPS_BASE

        trail_x: list[float] = [px]
        trail_y: list[float] = [py]
        kappas_seen: list[float] = [kappa]
        jerk_sq_sum = 0.0
        reached_k1 = False
        step_died = ""

        for _ in range(MAX_MICRO_STEPS):
            # Remaining 2D target vector r = P_{k+1} - p
            rx = tx - px
            ry = ty - py
            dist = max(math.hypot(rx, ry), 1e-8)
            rux = rx / dist
            ruy = ry / dist

            # Pure 2D vector sensors!
            v_dot_r = vx * rux + vy * ruy
            v_cross_r = vx * ruy - vy * rux
            v_dot_T = vx * Tx + vy * Ty
            v_cross_T = vx * Ty - vy * Tx
            rel_x = px - px0
            rel_y = py - py0
            lat_off = _clip((rel_x * Ty - rel_y * Tx) / len_k, -1.0, 1.0)
            prog_T = _clip((rel_x * Tx + rel_y * Ty) / len_k, -0.2, 1.2)
            rem_dist = _clip(dist / len_k, 0.0, 2.0)

            steer_in = [
                1.0,
                v_dot_r,
                v_cross_r,
                v_dot_T,
                v_cross_T,
                lat_off,
                prog_T,
                rem_dist,
                kappa / KAPPA_MAX,
                _clip(py, -0.2, 1.2),
                vy,
                chord_bend,
            ]
            u = float(steer_policy(steer_in)[0])
            jerk_sq_sum += (u * u) * ds_norm

            # Update curvature (steering wheel) with finite authority -> smooth inertia!
            kappa = _clip(kappa + u * STEER_JERK_MAX * ds_norm, -KAPPA_MAX, KAPPA_MAX)
            dth = kappa * ds_norm
            cur_th = math.atan2(vy, vx)
            new_th = _clip(cur_th + dth, -THETA_MAX, THETA_MAX)
            vx, vy = math.cos(new_th), math.sin(new_th)

            nx = px + ds * vx
            ny = py + ds * vy

            # Check crossing of target vertical x = tx BEFORE floor/ceil so exact landings succeed
            if nx >= tx:
                frac = (tx - px) / max(nx - px, 1e-12)
                y_cross = py + frac * (ny - py)
                if y_cross < FLOOR_CRASH_Y:
                    trail_x.append(tx)
                    trail_y.append(y_cross)
                    step_died = "floor_crash"
                    death_pt = (tx, y_cross)
                    partial_progress = _clip((px - px0) / max(dx_k, 1e-12), 0.0, 0.95)
                    break

                miss = abs(y_cross - ty)
                if miss <= gate_radius:
                    # CHECKPOINT HIT! Smoothly dock tiny gate residual onto pinned joint P_{k+1}.
                    trail_x.append(tx)
                    trail_y.append(y_cross)
                    m_len = len(trail_x)
                    res_y = ty - y_cross
                    if m_len > 2 and abs(res_y) > 1e-12:
                        for i_p in range(1, m_len):
                            w_dock = (i_p / (m_len - 1)) ** 2
                            trail_y[i_p] += w_dock * res_y
                    trail_y[-1] = ty

                    theta_in[k + 1] = new_th
                    theta_out[k + 1] = new_th
                    kappa_arr = kappa
                    miss_errors.append(miss)
                    span_jerks.append(jerk_sq_sum)

                    # Count genuine curvature sign flips inside this driven span
                    infl = 0
                    prev_s = 0
                    for kv in kappas_seen:
                        s_k = 1 if kv > 0.25 else (-1 if kv < -0.25 else 0)
                        if s_k != 0 and prev_s != 0 and s_k != prev_s:
                            infl += 1
                        if s_k != 0:
                            prev_s = s_k
                    span_inflections.append(infl)
                    reached_k1 = True
                    break
                else:
                    # MISSED THE DOT GATE! Die right here at (tx, y_cross)!
                    trail_x.append(tx)
                    trail_y.append(y_cross)
                    step_died = "missed_gate"
                    death_pt = (tx, y_cross)
                    # Reward getting closer to gate so evolution climbs smoothly out of Gen 0!
                    partial_progress = 0.85 * max(0.0, 1.0 - miss / 0.55)
                    break

            # Open-space crash checks
            if ny < FLOOR_CRASH_Y:
                # Interpolate exact floor hit
                frac_f = (py - FLOOR_CRASH_Y) / max(py - ny, 1e-12)
                fx = px + frac_f * (nx - px)
                trail_x.append(fx)
                trail_y.append(FLOOR_CRASH_Y)
                step_died = "floor_crash"
                death_pt = (fx, FLOOR_CRASH_Y)
                partial_progress = 0.75 * _clip((fx - px0) / max(dx_k, 1e-12), 0.0, 1.0)
                break

            if ny > CEIL_CRASH_Y:
                trail_x.append(nx)
                trail_y.append(ny)
                step_died = "ceil_crash"
                death_pt = (nx, ny)
                partial_progress = 0.4 * _clip((nx - px0) / max(dx_k, 1e-12), 0.0, 1.0)
                break

            px, py = nx, ny
            trail_x.append(px)
            trail_y.append(py)
            kappas_seen.append(kappa)

        else:
            step_died = "stalled"
            death_pt = (px, py)
            partial_progress = 0.6 * _clip((px - px0) / max(dx_k, 1e-12), 0.0, 0.95)

        span_xs.append(trail_x)
        span_ys.append(trail_y)
        span_lens.append(len_k)
        span_T.append((Tx, Ty))

        if record_frames:
            frames.append(
                GrowthFrame(
                    step_idx=k + 1,
                    reached=reached_k1,
                    died_reason=step_died,
                    span_xs=[list(sx) for sx in span_xs],
                    span_ys=[list(sy) for sy in span_ys],
                    hinged=list(hinged[: k + 2]),
                    ik_deltas=list(ik_deltas),
                    death_pt=death_pt,
                )
            )

        if not reached_k1:
            died_reason = step_died
            break

        dots_reached += 1

    # Flatten grown trail into continuous strictly increasing (xs, ys)
    flat_x: list[float] = []
    flat_y: list[float] = []
    for s_idx, (sx, sy) in enumerate(zip(span_xs, span_ys, strict=True)):
        start = 0 if s_idx == 0 else 1
        flat_x.extend(sx[start:])
        flat_y.extend(sy[start:])

    xs_arr = np.asarray(flat_x, dtype=np.float64)
    ys_arr = np.asarray(flat_y, dtype=np.float64)

    y_min = float(np.min(ys_arr)) if ys_arr.size else 0.0
    if ys_arr.size >= 2:
        dx_arr = np.maximum(np.diff(xs_arr), 0.0)
        neg_mid = np.maximum(-0.5 * (ys_arr[:-1] + ys_arr[1:]), 0.0)
        crash_l2 = float(np.sum((neg_mid**2) * dx_arr))
    else:
        crash_l2 = 0.0

    return SpineResult(
        taus=taus,
        y_dots=y_dots,
        xs=xs_arr,
        ys=ys_arr,
        dots_reached=dots_reached,
        n_targets=n - 1,
        survived_all=(dots_reached == n - 1),
        died_reason=died_reason,
        death_pt=death_pt,
        partial_progress=partial_progress if dots_reached < n - 1 else 0.0,
        miss_errors=miss_errors,
        span_jerks=span_jerks,
        span_inflections=span_inflections,
        hinged=np.asarray(hinged, dtype=bool),
        y_min=y_min,
        crash_l2=crash_l2,
        total_inflections=int(sum(span_inflections)),
        n_hinges=int(sum(hinged)),
        frames=frames,
    )


def grow_from_gauge(
    gauge: GaugeSlice,
    steer_policy: SteerPolicy,
    ik_policy: IkPolicy,
    *,
    gate_radius: float = GATE_RADIUS,
    record_frames: bool = False,
) -> SpineResult:
    """Grow a causal vector spine directly on a ``GaugeSlice``."""
    return grow_spine(
        gauge.tau,
        gauge.yn,
        steer_policy,
        ik_policy,
        origin_anchored=gauge.origin_anchored,
        gate_radius=gate_radius,
        record_frames=record_frames,
    )
