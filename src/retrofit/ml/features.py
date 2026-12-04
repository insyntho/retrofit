"""Feature extraction from ScanResult windows for the agnostic ObjectMoE."""

import numpy as np

from retrofit.types import FloatArray, ScanResult

_N_SAMPLES = 64


def _count_extrema(du: FloatArray) -> int:
    nonzero = np.where(np.abs(du) > 1e-3, np.sign(du), 0.0)
    clean = nonzero[nonzero != 0.0]
    if clean.size < 2:
        return 0
    return int(np.sum(np.diff(clean) != 0.0))


def extract_window_features(
    scan: ScanResult,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract resolution-invariant (6, 64) trajectory channels and (12,) box context vector."""
    traj = scan.trajectory
    tq = np.linspace(tau_start, tau_end, _N_SAMPLES, dtype=np.float64)

    u = np.interp(tq, traj.tau, traj.u)
    u_log = np.interp(tq, traj.tau, traj.u_log)
    du = np.interp(tq, traj.tau, traj.du)
    d2u = np.interp(tq, traj.tau, traj.d2u)
    d2u_log = np.interp(tq, traj.tau, traj.d2u_log)
    z_lin = np.interp(tq, traj.tau, traj.z_lin)
    z_log = np.interp(tq, traj.tau, traj.z_log)
    dens = np.interp(tq, traj.tau, scan.density)

    c0 = np.clip(u, 0.0, 1.0)
    c1 = np.clip(u_log / 5.0 + 1.0, 0.0, 1.0)
    c2 = np.arctan(du) / (0.5 * np.pi)
    c3 = np.tanh(z_lin / 4.0) * np.sign(d2u)
    c4 = np.tanh(z_log / 4.0) * np.sign(d2u_log)
    c5 = np.clip(dens / 60.0, 0.0, 1.0)
    curve = np.stack([c0, c1, c2, c3, c4, c5], axis=0).astype(np.float32)

    local_betas = [b for b in scan.betas if b.tau_end >= tau_start and b.tau_start <= tau_end]
    local_thetas = [th for th in scan.thetas if th.tau_end >= tau_start and th.tau_start <= tau_end]
    u_start = float(u[0])
    u_end = float(u[-1])
    overshoot = float(np.max(u) - max(u_start, u_end))
    peak_pos = float(np.argmax(u) / max(_N_SAMPLES - 1, 1))
    trough_pos = float(np.argmin(u) / max(_N_SAMPLES - 1, 1))
    n_extrema = _count_extrema(du)
    has_periodic = 1.0 if any(th.is_periodic for th in local_thetas) else 0.0

    context = np.array(
        [
            u_start,
            u_end,
            u_end - u_start,
            overshoot,
            peak_pos,
            trough_pos,
            min(len(local_betas) / 6.0, 1.0),
            min(len(local_thetas) / 3.0, 1.0),
            has_periodic,
            min(float(np.max(z_lin)) / 10.0, 1.0),
            min(float(np.max(z_log)) / 10.0, 1.0),
            min(n_extrema / 6.0, 1.0),
        ],
        dtype=np.float32,
    )
    return curve, context


def infer_geometry_regime(
    scan: ScanResult,
    *,
    tau_start: float = 0.0,
    tau_end: float = 1.0,
) -> int:
    """Infer geometric regime index (0..3) from trajectory elbows and extrema."""
    traj = scan.trajectory
    tq = np.linspace(tau_start, tau_end, _N_SAMPLES, dtype=np.float64)
    u = np.interp(tq, traj.tau, traj.u)
    du = np.interp(tq, traj.tau, traj.du)

    local_betas = [b for b in scan.betas if b.tau_end >= tau_start and b.tau_start <= tau_end]
    local_thetas = [th for th in scan.thetas if th.tau_end >= tau_start and th.tau_start <= tau_end]
    overshoot = float(np.max(u) - max(float(u[0]), float(u[-1])))
    n_extrema = _count_extrema(du)

    if any(th.is_periodic for th in local_thetas) or n_extrema >= 2:
        return 3
    if overshoot > 0.05 or len(local_betas) >= 2:
        return 2
    if len(local_betas) == 1:
        return 1
    return 0
