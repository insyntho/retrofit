"""Standalone causal T2L physics simulation and safe (256, 5) tensor builder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.stage1.preprocess.rail import Rail, build_rail

ZETA = 0.2
SWAY_WAVELENGTH = 0.08
NORM_FLOOR = 1e-2


@dataclass
class Trace:
    s: np.ndarray
    t_of_s: np.ndarray
    moment: np.ndarray
    sway: np.ndarray
    tension: np.ndarray
    motor: np.ndarray


def ride(rail: Rail, *, zeta: float = ZETA, wavelength: float = SWAY_WAVELENGTH) -> Trace:
    """Causal forward T2L ride on a Rail (rigid trolley, inextensible cable, damped load)."""
    s = rail.s
    theta = rail.theta
    kappa = rail.kappa
    S = float(s[-1])
    n = len(s)
    h = S / (n - 1)
    g = 2.0 * max(float(np.abs(kappa).max()), 1e-1)
    w0 = 2.0 * np.pi / (wavelength * S)
    L = g / (w0**2)

    sub = max(1, int(np.ceil(2.0 * w0 * h / 0.3)))
    hh = h / sub

    gx0 = kappa[0] * np.sin(theta[0])
    gy0 = -g - kappa[0] * np.cos(theta[0])
    phi = float(np.arctan2(gx0, -gy0))
    dphi = 0.0

    PHI = np.empty(n, dtype=np.float64)
    DPHI = np.empty(n, dtype=np.float64)
    PHI[0] = phi
    DPHI[0] = dphi

    def _accel(th: float, k: float, p: float, dp: float) -> float:
        gx = k * np.sin(th)
        gy = -g - k * np.cos(th)
        return (gx * np.cos(p) + gy * np.sin(p)) / L - 2.0 * zeta * w0 * dp

    for i in range(n - 1):
        th0, dth = float(theta[i]), float(theta[i + 1] - theta[i])
        k0, dk = float(kappa[i]), float(kappa[i + 1] - kappa[i])
        for j in range(sub):
            f0 = j / sub
            f1 = (j + 0.5) / sub
            f2 = (j + 1.0) / sub
            th_a, k_a = th0 + f0 * dth, k0 + f0 * dk
            th_m, k_m = th0 + f1 * dth, k0 + f1 * dk
            th_b, k_b = th0 + f2 * dth, k0 + f2 * dk

            k1p = dphi
            k1v = _accel(th_a, k_a, phi, dphi)
            k2p = dphi + 0.5 * hh * k1v
            k2v = _accel(th_m, k_m, phi + 0.5 * hh * k1p, dphi + 0.5 * hh * k1v)
            k3p = dphi + 0.5 * hh * k2v
            k3v = _accel(th_m, k_m, phi + 0.5 * hh * k2p, dphi + 0.5 * hh * k2v)
            k4p = dphi + hh * k3v
            k4v = _accel(th_b, k_b, phi + hh * k3p, dphi + hh * k3v)

            phi = phi + (hh / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            dphi = dphi + (hh / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        PHI[i + 1] = phi
        DPHI[i + 1] = dphi

    gx = kappa * np.sin(theta)
    gy = -g - kappa * np.cos(theta)
    ex = np.sin(PHI)
    ey = -np.cos(PHI)
    T = gx * ex + gy * ey + L * (DPHI**2)
    motor = np.sin(theta) - (T / g) * (ex * np.cos(theta) + ey * np.sin(theta))
    return Trace(
        s=s,
        t_of_s=rail.t_of_s,
        moment=kappa.copy(),
        sway=np.degrees(PHI),
        tension=T / g - 1.0,
        motor=motor,
    )


def trace_to_tensor(tr: Trace, *, floor: float = NORM_FLOOR) -> np.ndarray:
    """Build safe continuous (N, 5) tensor: (t, moment_norm, sway_norm, tension_norm, motor).

    - t in [0, 1] and motor in [-1, 1] stay RAW (scale-invariant, preserves slope magnitude).
    - moment, sway, tension normalized with floored peak max(max(|c|), floor) so flat lines
      stay cleanly at 0 instead of amplifying float noise to +-1.
    """
    m_scale = max(float(np.abs(tr.moment).max()), floor)
    sw_scale = max(float(np.abs(tr.sway).max()), 1.0)  # sway is in degrees
    tn_scale = max(float(np.abs(tr.tension).max()), floor)
    return np.stack(
        [
            tr.t_of_s,
            tr.moment / m_scale,
            tr.sway / sw_scale,
            tr.tension / tn_scale,
            tr.motor,
        ],
        axis=-1,
    ).astype(np.float32)


def dots_to_tensor(t, y, *, n: int = 256) -> tuple[np.ndarray, Rail, Trace]:
    """Full sensory frontend: exact dots -> Rail -> T2L Trace -> safe (n, 5) float32 tensor."""
    rail = build_rail(t, y, n=n)
    tr = ride(rail)
    return trace_to_tensor(tr), rail, tr
