"""One T2L ride: rigid trolley locked to the rail, inextensible steel cable, heavy damped load.

The trolley moves at unit speed along arc length s. In its frame the load feels
G = g - a_trolley with a_trolley = kappa * N. The cable angle phi obeys
    L phi'' = G . e_phi - 2 zeta w0 L phi'
and the cable tension is read out, never modelled as a spring:
    T = G . e_r + L phi'^2.
The motor holds the speed: F = sin(theta) - (T/g) e_r . tau.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS = ("moment", "sway", "tension", "motor")
ZETA = 0.2
SWAY_WAVELENGTH = 0.08
ZONE_LEVEL = 0.45


@dataclass
class Trace:
    s: np.ndarray
    moment: np.ndarray
    sway: np.ndarray
    tension: np.ndarray
    motor: np.ndarray

    def stack(self) -> np.ndarray:
        return np.stack([getattr(self, c) for c in CHANNELS])


def ride(s, theta, kappa, zeta: float = ZETA, wavelength: float = SWAY_WAVELENGTH) -> Trace:
    """Causal forward ride. Accepts (n,) or batched (b, n) arrays on per-row uniform grids."""
    s, theta, kappa = (np.atleast_2d(np.asarray(a, float)) for a in (s, theta, kappa))
    S = s[:, -1]
    h = S / (s.shape[1] - 1)
    g = 2.0 * np.maximum(np.abs(kappa).max(1), 1e-6)
    w0 = 2 * np.pi / (wavelength * S)
    L = g / w0**2

    def accel(i, frac, phi, dphi):
        th = theta[:, i] + frac * (theta[:, min(i + 1, theta.shape[1] - 1)] - theta[:, i])
        k = kappa[:, i] + frac * (kappa[:, min(i + 1, kappa.shape[1] - 1)] - kappa[:, i])
        gx, gy = k * np.sin(th), -g - k * np.cos(th)
        return (gx * np.cos(phi) + gy * np.sin(phi)) / L - 2 * zeta * w0 * dphi

    n = s.shape[1]
    sub = max(1, int(np.ceil(2.0 * (w0 * h).max() / 0.3)))
    hh = h / sub
    gx0, gy0 = kappa[:, 0] * np.sin(theta[:, 0]), -g - kappa[:, 0] * np.cos(theta[:, 0])
    phi = np.arctan2(gx0, -gy0)
    dphi = np.zeros_like(phi)
    PHI, DPHI = np.empty_like(s), np.empty_like(s)
    PHI[:, 0], DPHI[:, 0] = phi, dphi
    for i in range(n - 1):
        for j in range(sub):
            f0, f1 = j / sub, (j + 0.5) / sub
            f2 = (j + 1) / sub
            k1p, k1v = dphi, accel(i, f0, phi, dphi)
            k2p, k2v = (
                dphi + 0.5 * hh * k1v,
                accel(i, f1, phi + 0.5 * hh * k1p, dphi + 0.5 * hh * k1v),
            )
            k3p, k3v = (
                dphi + 0.5 * hh * k2v,
                accel(i, f1, phi + 0.5 * hh * k2p, dphi + 0.5 * hh * k2v),
            )
            k4p, k4v = dphi + hh * k3v, accel(i, f2, phi + hh * k3p, dphi + hh * k3v)
            phi = phi + hh / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            dphi = dphi + hh / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        PHI[:, i + 1], DPHI[:, i + 1] = phi, dphi
    gx, gy = kappa * np.sin(theta), -g[:, None] - kappa * np.cos(theta)
    ex, ey = np.sin(PHI), -np.cos(PHI)
    T = gx * ex + gy * ey + L[:, None] * DPHI**2
    motor = np.sin(theta) - T / g[:, None] * (ex * np.cos(theta) + ey * np.sin(theta))
    out = Trace(s, kappa.copy(), np.degrees(PHI), T / g[:, None] - 1.0, motor)
    if out.s.shape[0] == 1:
        out = Trace(*(a[0] for a in (out.s, out.moment, out.sway, out.tension, out.motor)))
    return out


def activity(tr: Trace) -> np.ndarray:
    chans = [tr.moment, tr.sway, tr.tension]
    return sum(np.abs(c) / max(np.abs(c).max(), 1e-12) for c in chans) / 3


def runs(mask) -> list[tuple[int, int]]:
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=False))


def active_zones(tr: Trace, level: float | str = ZONE_LEVEL, gap: float = 0.03, keep: float = 0.01):
    """Loud stretches of the ride. The opening level was set from 210 human bend labels (Csa)."""
    h = activity(tr)
    S = tr.s[-1]
    thr = h.mean() if level == "mean" else np.quantile(h, level)
    merged = []
    for a, b in runs(h > thr):
        if merged and tr.s[a] - tr.s[merged[-1][1] - 1] < gap * S:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(tr.s[a], tr.s[b - 1]) for a, b in merged if tr.s[b - 1] - tr.s[a] > keep * S]
