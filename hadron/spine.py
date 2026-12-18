"""Causal Head-Growth + Pinned-Joint Elastic-Bone FK/IK Spine Physics.

Core physical model in canonical dimensionless gauge coordinates ``(tau, y) in [0, 1]^2``:

- **Real Joints:** Observed dots ``P_0, ..., P_{N-1}`` act as articulated joints
  (pinned at ``P_j`` on clean data, with an optional bounded elastic socket for
  high-frequency measurement jitter).
- **Fake Elastic Bones:** Each span between joint ``j`` and joint ``j + 1`` is a
  continuous, infinite-resolution, strictly forward-time cubic Bezier curve
  uniquely determined by joint angles ``(theta_j_out, theta_{j+1}_in)`` and
  handle reach ``alpha_j``. Because horizontal handle projections are strictly
  bounded by ``0.48 * dtau_j``, ``x'(u) > 0`` holds mathematically for all
  angles ``theta in (-pi/2, pi/2)``.
- **Strict Causality (FK/IK):** The organism grows strictly one dot at a time
  (``k = 1 -> 2 -> ... -> N - 2``). At step ``k`` it only observes the newly
  revealed next dot ``P_{k+1}`` and its own already-grown tail ``0..k``.
  Turning the head at joint ``k`` launches an elastic Inverse Kinematics (IK)
  torque wave backward down tail joints ``k - 1 -> k - 2 -> ... -> 0``, flexing
  earlier elastic bones smoothly — unless a discrete C0 hinge gate breaks the
  joint to protect the tail from tearing (e.g. regime switches or y = 0 floor).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hadron.gauge import GaugeSlice

THETA_MAX: float = math.pi * 0.5 - 0.004  # ~89.77 deg -> tan(theta_max) ~ 250
HANDLE_X_CAP: float = 0.48  # guarantees x'(u) > 0 strictly on every Bezier bone
SOCKET_MAX: float = 0.12  # maximum elastic socket compliance on noisy interior dots
IK_TORQUE_EPS: float = 1e-3  # stop propagating negligible IK ripples

# Precomputed quadrature basis on [0, 1] for vectorized batch bone diagnostics (17 nodes).
_U_DIAG = np.linspace(0.0, 1.0, 17, dtype=np.float64)[None, :]  # [1, 17]
_OMU = 1.0 - _U_DIAG
_B0 = _OMU**3
_B1 = 3.0 * (_OMU**2) * _U_DIAG
_B2 = 3.0 * _OMU * (_U_DIAG**2)
_B3 = _U_DIAG**3

_DB0 = -3.0 * (_OMU**2)
_DB1 = 3.0 * (_OMU**2) - 6.0 * _OMU * _U_DIAG
_DB2 = 6.0 * _OMU * _U_DIAG - 3.0 * (_U_DIAG**2)
_DB3 = 3.0 * (_U_DIAG**2)

_DDB0 = 6.0 * _OMU
_DDB1 = -12.0 * _OMU + 6.0 * _U_DIAG
_DDB2 = 6.0 * _OMU - 12.0 * _U_DIAG
_DDB3 = 6.0 * _U_DIAG
_DU_DIAG: float = 1.0 / 16.0

HeadPolicy = Callable[[list[float]], list[float]]
IkPolicy = Callable[[list[float]], list[float]]

HEAD_INPUT_NAMES: tuple[str, ...] = (
    "bias",
    "dphi_turn",
    "chord_turn",
    "prev_turn",
    "zigzag_cue",
    "bridge_err",
    "tail_bend",
    "log_len_ratio",
    "log_dt_ratio",
    "y_curr",
    "y_next",
    "phi_norm",
)
HEAD_OUTPUT_NAMES: tuple[str, ...] = (
    "neck_blend",
    "arrival_shape",
    "hinge_gate",
    "bone_taut",
    "socket_slack",
)

IK_INPUT_NAMES: tuple[str, ...] = (
    "bias",
    "torque_in",
    "entry_bend",
    "exit_bend",
    "log_len_ratio",
    "y_joint",
    "bone_y_min",
    "is_tail_tip",
)
IK_OUTPUT_NAMES: tuple[str, ...] = (
    "ik_transfer",
    "bone_retaut",
    "ik_hinge",
)

N_HEAD_IN: int = len(HEAD_INPUT_NAMES)
N_HEAD_OUT: int = len(HEAD_OUTPUT_NAMES)
N_IK_IN: int = len(IK_INPUT_NAMES)
N_IK_OUT: int = len(IK_OUTPUT_NAMES)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def bone_control_points(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    theta0: float,
    theta1: float,
    alpha0: float,
    alpha1: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Return cubic Bezier control points ``(x0, y0, cx1, cy1, cx2, cy2, x1, y1)``.

    Strict forward time ``x'(u) > 0`` is mathematically guaranteed because
    ``cx1 <= x0 + 0.48 * dx < x1 - 0.48 * dx <= cx2``.
    """
    dx = x1 - x0
    dy = y1 - y0
    chord = math.hypot(dx, dy)
    t0 = _clip(theta0, -THETA_MAX, THETA_MAX)
    t1 = _clip(theta1, -THETA_MAX, THETA_MAX)
    c0, s0 = math.cos(t0), math.sin(t0)
    c1, s1 = math.cos(t1), math.sin(t1)

    r0 = min(alpha0 * chord, (HANDLE_X_CAP * dx) / max(c0, 1e-6))
    r1 = min(alpha1 * chord, (HANDLE_X_CAP * dx) / max(c1, 1e-6))

    cx1 = x0 + r0 * c0
    cy1 = y0 + r0 * s0
    cx2 = x1 - r1 * c1
    cy2 = y1 - r1 * s1
    return x0, y0, cx1, cy1, cx2, cy2, x1, y1


def _all_bones_control_points(
    taus: np.ndarray,
    ys: np.ndarray,
    theta_out: np.ndarray,
    theta_in: np.ndarray,
    alpha_out: np.ndarray,
    alpha_in: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Vectorized cubic Bezier control points for all ``N - 1`` bones at once."""
    x0 = taus[:-1]
    y0 = ys[:-1]
    x1 = taus[1:]
    y1 = ys[1:]
    dx = x1 - x0
    dy = y1 - y0
    chord = np.hypot(dx, dy)

    t0 = np.clip(theta_out[:-1], -THETA_MAX, THETA_MAX)
    t1 = np.clip(theta_in[1:], -THETA_MAX, THETA_MAX)
    c0, s0 = np.cos(t0), np.sin(t0)
    c1, s1 = np.cos(t1), np.sin(t1)

    r0 = np.minimum(alpha_out * chord, (HANDLE_X_CAP * dx) / np.maximum(c0, 1e-6))
    r1 = np.minimum(alpha_in * chord, (HANDLE_X_CAP * dx) / np.maximum(c1, 1e-6))

    cx1 = x0 + r0 * c0
    cy1 = y0 + r0 * s0
    cx2 = x1 - r1 * c1
    cy2 = y1 - r1 * s1
    return x0, y0, cx1, cy1, cx2, cy2, x1, y1


def _batch_bone_diagnostics(
    x0: np.ndarray,
    y0: np.ndarray,
    cx1: np.ndarray,
    cy1: np.ndarray,
    cx2: np.ndarray,
    cy2: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
) -> tuple[float, float, float, float, int, list[tuple[float, float]]]:
    """Vectorized exact geometric diagnostics across all ``B = N - 1`` bones in one shot."""
    xs = _B0 * x0[:, None] + _B1 * cx1[:, None] + _B2 * cx2[:, None] + _B3 * x1[:, None]
    ys = _B0 * y0[:, None] + _B1 * cy1[:, None] + _B2 * cy2[:, None] + _B3 * y1[:, None]

    min_idxs = np.argmin(ys, axis=1)
    row_idx = np.arange(ys.shape[0])
    y_mins = ys[row_idx, min_idxs]
    y_min_all = float(np.min(y_mins))

    crash_points: list[tuple[float, float]] = []
    for b in range(ys.shape[0]):
        if y_mins[b] < -1e-6:
            crash_points.append((float(xs[b, min_idxs[b]]), float(y_mins[b])))

    dx_du = _DB0 * x0[:, None] + _DB1 * cx1[:, None] + _DB2 * cx2[:, None] + _DB3 * x1[:, None]
    dy_du = _DB0 * y0[:, None] + _DB1 * cy1[:, None] + _DB2 * cy2[:, None] + _DB3 * y1[:, None]
    ddx_du = _DDB0 * x0[:, None] + _DDB1 * cx1[:, None] + _DDB2 * cx2[:, None] + _DDB3 * x1[:, None]
    ddy_du = _DDB0 * y0[:, None] + _DDB1 * cy1[:, None] + _DDB2 * cy2[:, None] + _DDB3 * y1[:, None]

    neg = np.maximum(-ys, 0.0)
    dtau = np.maximum(dx_du, 0.0) * _DU_DIAG
    crash_l2 = float(np.sum((neg**2) * dtau))

    speed = np.hypot(dx_du, dy_du)
    ds = speed * _DU_DIAG
    denom = np.maximum(speed**3, 1e-10)
    kappa = (dx_du * ddy_du - dy_du * ddx_du) / denom

    bend_energy = float(np.sum((kappa**2) * ds))
    dk = np.diff(kappa, axis=1)
    ds_mid = np.maximum(0.5 * (ds[:, :-1] + ds[:, 1:]), 1e-8)
    mvc_energy = float(np.sum((dk**2) / ds_mid))

    # Count genuine curvature sign flips per bone (ignore numerical dust).
    k_scale = np.maximum(np.max(np.abs(kappa), axis=1, keepdims=True), 1.0)
    thresh = 0.02 * k_scale
    signs = np.where(kappa > thresh, 1, np.where(kappa < -thresh, -1, 0))
    total_inflections = 0
    for b in range(signs.shape[0]):
        nz = signs[b][signs[b] != 0]
        if nz.size > 1:
            total_inflections += int(np.sum(nz[1:] != nz[:-1]))

    return y_min_all, crash_l2, bend_energy, mvc_energy, total_inflections, crash_points


@dataclass
class GrowthFrame:
    """Snapshot of the living spine right after growing to joint ``head_idx``."""

    head_idx: int
    taus: list[float]
    ys: list[float]
    theta_in: list[float]
    theta_out: list[float]
    alpha_out: list[float]
    alpha_in: list[float]
    hinged: list[bool]
    ik_deltas: list[float]  # angle rotation applied to each tail joint during this step


@dataclass
class SpineResult:
    """Completed continuous analog spine grown causally across ``N`` joints."""

    taus: np.ndarray  # [N] joint tau coordinates
    y_dots: np.ndarray  # [N] raw normalized dot heights
    y_joints: np.ndarray  # [N] actual joint heights (equals y_dots if rigid)
    theta_in: np.ndarray  # [N] incoming joint tangent angles
    theta_out: np.ndarray  # [N] outgoing joint tangent angles
    alpha_out: np.ndarray  # [N-1] outgoing handle factor per bone
    alpha_in: np.ndarray  # [N-1] incoming handle factor per bone
    hinged: np.ndarray  # [N] bool: True if C0 joint-break hinge fired at joint j
    y_min: float
    crash_l2: float
    crash_points: list[tuple[float, float]] = field(default_factory=list)
    bend_energy: float = 0.0
    mvc_energy: float = 0.0
    total_inflections: int = 0
    n_hinges: int = 0
    socket_l2: float = 0.0
    frames: list[GrowthFrame] = field(default_factory=list)
    _cp: tuple[np.ndarray, ...] | None = field(default=None, repr=False)

    def _get_cp(self) -> tuple[np.ndarray, ...]:
        if self._cp is None:
            self._cp = _all_bones_control_points(
                self.taus,
                self.y_joints,
                self.theta_out,
                self.theta_in,
                self.alpha_out,
                self.alpha_in,
            )
        return self._cp

    def eval(self, tau_q: float | np.ndarray, *, clamp_nonneg: bool = False) -> np.ndarray:
        """Vectorized continuous analog spine evaluation ``y(tau_q)`` via Newton inversion.

        Because ``x'(u) > 0`` strictly on every bone, ``x(u) = tau`` has a unique
        root ``u in [0, 1]`` and converges to machine precision in 7 iterations.
        """
        q = np.asarray(tau_q, dtype=np.float64)
        scalar = q.ndim == 0
        q_flat = np.atleast_1d(q).reshape(-1)
        if q_flat.size == 0:
            return np.empty_like(q)

        taus = self.taus
        n_bones = taus.shape[0] - 1
        q_clamped = np.clip(q_flat, float(taus[0]), float(taus[-1]))
        seg = np.clip(np.searchsorted(taus, q_clamped, side="right") - 1, 0, n_bones - 1)

        bx0, by0, bcx1, bcy1, bcx2, bcy2, bx1, by1 = self._get_cp()
        x0 = bx0[seg]
        y0 = by0[seg]
        cx1 = bcx1[seg]
        cy1 = bcy1[seg]
        cx2 = bcx2[seg]
        cy2 = bcy2[seg]
        x1 = bx1[seg]
        y1 = by1[seg]

        dx = np.maximum(x1 - x0, 1e-12)
        u = np.clip((q_clamped - x0) / dx, 0.0, 1.0)
        lo = np.zeros_like(u)
        hi = np.ones_like(u)
        at_left = q_clamped <= x0 + 1e-14
        at_right = q_clamped >= x1 - 1e-14
        u = np.where(at_left, 0.0, np.where(at_right, 1.0, u))

        for _ in range(7):
            omu = 1.0 - u
            bx = (
                (omu**3) * x0
                + 3.0 * (omu**2) * u * cx1
                + 3.0 * omu * (u**2) * cx2
                + (u**3) * x1
            )
            err = bx - q_clamped
            done = np.abs(err) <= 1e-13
            if bool(np.all(done)):
                break
            lo = np.where(err < 0.0, u, lo)
            hi = np.where(err > 0.0, u, hi)
            dbx = (
                3.0 * (omu**2) * (cx1 - x0)
                + 6.0 * omu * u * (cx2 - cx1)
                + 3.0 * (u**2) * (x1 - cx2)
            )
            u_new = u - err / np.maximum(dbx, 1e-12)
            inside = (u_new > lo) & (u_new < hi)
            u_next = np.where(inside, u_new, 0.5 * (lo + hi))
            u = np.where(done, u, u_next)

        omu = 1.0 - u
        out = (
            (omu**3) * y0
            + 3.0 * (omu**2) * u * cy1
            + 3.0 * omu * (u**2) * cy2
            + (u**3) * y1
        )
        if clamp_nonneg:
            out = np.maximum(out, 0.0)
        out = out.reshape(q.shape)
        return out[()] if scalar else out


def grow_spine(
    tau: np.ndarray,
    yn: np.ndarray,
    head_policy: HeadPolicy,
    ik_policy: IkPolicy,
    *,
    origin_anchored: bool = False,
    allow_socket: bool = True,
    record_frames: bool = False,
) -> SpineResult:
    """Grow an articulated elastic spine strictly causally from dot 0 to dot N - 1.

    At every step ``k``, the organism ONLY sees the next dot ``P_{k+1}`` and
    its own already-grown body behind it ``0..k``. Turning the head launches
    an elastic IK torque ripple backward down the tail ``k - 1 -> ... -> 0``.
    """
    n = int(tau.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 dots to grow a spine, got {n}.")

    taus = np.asarray(tau, dtype=np.float64)
    y_dots = np.asarray(yn, dtype=np.float64)
    y_joints = y_dots.copy()

    theta_in = np.zeros(n, dtype=np.float64)
    theta_out = np.zeros(n, dtype=np.float64)
    alpha_out = np.full(n - 1, 0.33, dtype=np.float64)
    alpha_in = np.full(n - 1, 0.33, dtype=np.float64)
    hinged = np.zeros(n, dtype=bool)

    phis = np.zeros(n - 1, dtype=np.float64)
    lens = np.zeros(n - 1, dtype=np.float64)
    dts = np.zeros(n - 1, dtype=np.float64)

    # --- Big Bang: sprout straight shoot from P_0 -> P_1 ---
    dt0 = float(taus[1] - taus[0])
    dy0 = float(y_joints[1] - y_joints[0])
    phi0 = math.atan2(dy0, dt0)
    phis[0] = phi0
    lens[0] = math.hypot(dt0, dy0)
    dts[0] = dt0
    theta_in[0] = phi0
    theta_out[0] = phi0
    theta_in[1] = phi0
    theta_out[1] = phi0

    frames: list[GrowthFrame] = []
    if record_frames:
        frames.append(
            GrowthFrame(
                head_idx=1,
                taus=taus[:2].tolist(),
                ys=y_joints[:2].tolist(),
                theta_in=theta_in[:2].tolist(),
                theta_out=theta_out[:2].tolist(),
                alpha_out=alpha_out[:1].tolist(),
                alpha_in=alpha_in[:1].tolist(),
                hinged=hinged[:2].tolist(),
                ik_deltas=[0.0, 0.0],
            )
        )

    # --- Causal Growth Loop: reveal P_{k+1}, bend head, ripple IK down tail ---
    for k in range(1, n - 1):
        dt_k = float(taus[k + 1] - taus[k])
        dy_k = float(y_joints[k + 1] - y_joints[k])
        phi_k = math.atan2(dy_k, dt_k)
        len_k = math.hypot(dt_k, dy_k)
        phis[k] = phi_k
        lens[k] = len_k
        dts[k] = dt_k

        phi_prev = float(phis[k - 1])
        len_prev = float(lens[k - 1])
        dt_prev = float(dts[k - 1])

        # Strictly causal linear bridge P_{k-1} -> P_{k+1} evaluated at tau_k
        frac_k = (float(taus[k]) - float(taus[k - 1])) / max(
            float(taus[k + 1]) - float(taus[k - 1]), 1e-12
        )
        y_lin_k = float(y_joints[k - 1]) + frac_k * (
            float(y_joints[k + 1]) - float(y_joints[k - 1])
        )
        bridge_err = _clip((y_lin_k - float(y_dots[k])) * 2.5, -1.0, 1.0)

        dphi_turn = (phi_k - float(theta_in[k])) / math.pi
        chord_turn = (phi_k - phi_prev) / math.pi
        prev_turn = ((phi_prev - float(phis[k - 2])) / math.pi) if k >= 2 else 0.0
        zigzag_cue = math.tanh(8.0 * chord_turn * prev_turn) if k >= 2 else 0.0
        tail_bend = (float(theta_in[k]) - phi_prev) / math.pi
        log_len_ratio = _clip(math.log((len_k + 1e-4) / (len_prev + 1e-4)) / 3.0, -1.0, 1.0)
        log_dt_ratio = _clip(math.log((dt_k + 1e-4) / (dt_prev + 1e-4)) / 3.0, -1.0, 1.0)
        y_curr = float(y_joints[k])
        y_next = float(y_joints[k + 1])
        phi_norm = phi_k / (math.pi * 0.5)

        head_in = [
            1.0,
            dphi_turn,
            chord_turn,
            prev_turn,
            zigzag_cue,
            bridge_err,
            tail_bend,
            log_len_ratio,
            log_dt_ratio,
            y_curr,
            y_next,
            phi_norm,
        ]
        h_out = head_policy(head_in)
        o_neck, o_arr, o_hinge, o_taut, o_socket = (
            float(h_out[0]),
            float(h_out[1]),
            float(h_out[2]),
            float(h_out[3]),
            float(h_out[4]),
        )

        # Optional bounded elastic joint socket (strictly causal bridge P_{k-1}..P_{k+1}).
        if allow_socket and not (k == 0 and origin_anchored):
            if o_socket > 0.20 and float(y_dots[k]) > 1e-6:
                slack = (o_socket - 0.20) / 0.80
                delta_y = _clip(
                    0.85 * slack * (y_lin_k - float(y_dots[k])), -SOCKET_MAX, SOCKET_MAX
                )
                y_joints[k] = max(0.0, float(y_dots[k]) + delta_y)
                phis[k - 1] = math.atan2(
                    float(y_joints[k] - y_joints[k - 1]), float(taus[k] - taus[k - 1])
                )
                lens[k - 1] = math.hypot(
                    float(taus[k] - taus[k - 1]), float(y_joints[k] - y_joints[k - 1])
                )
                dy_k = float(y_joints[k + 1] - y_joints[k])
                phi_k = math.atan2(dy_k, dt_k)
                len_k = math.hypot(dt_k, dy_k)
                phis[k] = phi_k
                lens[k] = len_k

        a_new = _clip(0.30 + 0.15 * o_taut, 0.10, 0.46)
        alpha_out[k] = a_new
        alpha_in[k] = a_new

        ik_deltas = [0.0] * (k + 2)
        old_th_k = float(theta_in[k])

        if o_hinge > 0.40:
            hinged[k] = True
            blend_h = 0.75 + 0.25 * o_neck
            th_out_k = _clip(old_th_k + blend_h * (phi_k - old_th_k), -THETA_MAX, THETA_MAX)
            theta_out[k] = th_out_k
            torque = 0.0
        else:
            hinged[k] = False
            blend = 0.50 + 0.75 * o_neck
            th_new_k = _clip(old_th_k + blend * (phi_k - old_th_k), -THETA_MAX, THETA_MAX)
            theta_in[k] = th_new_k
            theta_out[k] = th_new_k
            torque = th_new_k - old_th_k
            ik_deltas[k] = torque

        arr_gain = 0.55 + 0.75 * o_arr
        th_arr = _clip(
            phi_k + arr_gain * (phi_k - float(theta_out[k])),
            -THETA_MAX,
            THETA_MAX,
        )
        theta_in[k + 1] = th_arr
        theta_out[k + 1] = th_arr

        # --- Backward IK Wave down the already-grown tail: j = k - 1 -> ... -> 0 ---
        j = k - 1
        while j >= 0 and abs(torque) > IK_TORQUE_EPS:
            phi_j = float(phis[j])
            len_j = float(lens[j])
            len_child = float(lens[j + 1])

            _, _, _, cy1, _, cy2, _, _ = bone_control_points(
                float(taus[j]),
                float(y_joints[j]),
                float(taus[j + 1]),
                float(y_joints[j + 1]),
                float(theta_out[j]),
                float(theta_in[j + 1]),
                float(alpha_out[j]),
                float(alpha_in[j]),
            )
            bone_y_min = min(float(y_joints[j]), float(y_joints[j + 1]), cy1, cy2)

            ik_in = [
                1.0,
                _clip(torque / math.pi, -1.0, 1.0),
                (float(theta_out[j]) - phi_j) / math.pi,
                (float(theta_in[j + 1]) - phi_j) / math.pi,
                _clip(math.log((len_j + 1e-4) / (len_child + 1e-4)) / 3.0, -1.0, 1.0),
                float(y_joints[j]),
                _clip(bone_y_min, -0.5, 1.0),
                1.0 if j == 0 else 0.0,
            ]
            ik_out = ik_policy(ik_in)
            o_transfer, o_retaut, o_ik_hinge = (
                float(ik_out[0]),
                float(ik_out[1]),
                float(ik_out[2]),
            )

            c_j = 0.45 + 0.60 * o_transfer
            delta_j = -c_j * torque

            a_adj = _clip(float(alpha_out[j]) + 0.06 * o_retaut, 0.10, 0.46)
            alpha_out[j] = a_adj
            alpha_in[j] = a_adj

            old_out_j = float(theta_out[j])
            new_out_j = _clip(old_out_j + delta_j, -THETA_MAX, THETA_MAX)
            actual_delta_j = new_out_j - old_out_j
            theta_out[j] = new_out_j
            ik_deltas[j] = actual_delta_j

            if j == 0:
                theta_in[0] = new_out_j
                break

            if hinged[j] or o_ik_hinge > 0.65:
                hinged[j] = True
                break

            theta_in[j] = new_out_j
            torque = actual_delta_j
            j -= 1

        if record_frames:
            frames.append(
                GrowthFrame(
                    head_idx=k + 1,
                    taus=taus[: k + 2].tolist(),
                    ys=y_joints[: k + 2].tolist(),
                    theta_in=theta_in[: k + 2].tolist(),
                    theta_out=theta_out[: k + 2].tolist(),
                    alpha_out=alpha_out[: k + 1].tolist(),
                    alpha_in=alpha_in[: k + 1].tolist(),
                    hinged=hinged[: k + 2].tolist(),
                    ik_deltas=ik_deltas,
                )
            )

    cp = _all_bones_control_points(taus, y_joints, theta_out, theta_in, alpha_out, alpha_in)
    y_min_all, crash_l2_all, bend_all, mvc_all, infl_all, crash_points = _batch_bone_diagnostics(
        *cp
    )

    socket_l2 = float(np.mean((y_joints - y_dots) ** 2))
    return SpineResult(
        taus=taus,
        y_dots=y_dots,
        y_joints=y_joints,
        theta_in=theta_in,
        theta_out=theta_out,
        alpha_out=alpha_out,
        alpha_in=alpha_in,
        hinged=hinged,
        y_min=y_min_all,
        crash_l2=crash_l2_all,
        crash_points=crash_points,
        bend_energy=bend_all,
        mvc_energy=mvc_all,
        total_inflections=infl_all,
        n_hinges=int(np.sum(hinged)),
        socket_l2=socket_l2,
        frames=frames,
        _cp=cp,
    )


def grow_from_gauge(
    gauge: GaugeSlice,
    head_policy: HeadPolicy,
    ik_policy: IkPolicy,
    *,
    allow_socket: bool = True,
    record_frames: bool = False,
) -> SpineResult:
    """Convenience wrapper growing a causal spine directly from a ``GaugeSlice``."""
    return grow_spine(
        gauge.tau,
        gauge.yn,
        head_policy,
        ik_policy,
        origin_anchored=gauge.origin_anchored,
        allow_socket=allow_socket,
        record_frames=record_frames,
    )
