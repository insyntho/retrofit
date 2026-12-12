"""The T2L: one ride along the rail. It measures; it never spells.

A rigid trolley is locked to the rail and moves at unit speed in arc length s. A heavy load
hangs from it on an inextensible steel cable (length L) with light damping. In the trolley's
frame the load feels G = g - a_trolley, where a_trolley = kappa * N (centripetal, N = normal).
The cable angle phi obeys

    L phi'' = G . e_phi - 2 zeta w0 L phi'

and the cable tension is read out (the cable is never modelled as a spring):

    T = G . e_r + L phi'^2.

The motor holds the speed against gravity and the cable pull along the tangent tau:

    F = sin(theta) - (T / g) e_r . tau.

The ride is causal: it starts at the left end and only ever moves forward.

Output: the T2L trace, four measurements along s.
    moment   bending moment of the rail = signed curvature kappa(s)
    sway     cable angle phi(s) in degrees
    tension  T/g - 1
    motor    F
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rail import Rail

CHANNELS = ("moment", "sway", "tension", "motor")
ZETA = 0.2
SWAY_WAVELENGTH = 0.08
GRID = 256


@dataclass(frozen=True)
class Trace:
    s: np.ndarray
    moment: np.ndarray
    sway: np.ndarray
    tension: np.ndarray
    motor: np.ndarray

    def stack(self) -> np.ndarray:
        return np.stack([getattr(self, c) for c in CHANNELS])

    def on_grid(self, n: int = GRID) -> np.ndarray:
        """The four channels resampled on n uniform arc-length points, shape (4, n)."""
        g = np.linspace(0.0, self.s[-1], n)
        return np.stack([np.interp(g, self.s, c) for c in self.stack()])


def ride(rail: Rail, zeta: float = ZETA, wavelength: float = SWAY_WAVELENGTH) -> Trace:
    return ride_arrays(rail.s, rail.theta, rail.kappa, zeta, wavelength)


def ride_arrays(s, theta, kappa, zeta: float = ZETA, wavelength: float = SWAY_WAVELENGTH) -> Trace:
    """Ride on (n,) arrays, or a batch on (b, n) arrays (each row on its own uniform grid)."""
    s, theta, kappa = (np.atleast_2d(np.asarray(a, float)) for a in (s, theta, kappa))
    n = s.shape[1]
    length = s[:, -1]
    h = length / (n - 1)
    g = 2.0 * np.maximum(np.abs(kappa).max(1), 1e-6)
    w0 = 2 * np.pi / (wavelength * length)
    cable = g / w0**2

    def lerp(a, i, frac):
        return a[:, i] + frac * (a[:, min(i + 1, n - 1)] - a[:, i])

    def phi_accel(i, frac, phi, dphi):
        th, k = lerp(theta, i, frac), lerp(kappa, i, frac)
        gx, gy = k * np.sin(th), -g - k * np.cos(th)
        return (gx * np.cos(phi) + gy * np.sin(phi)) / cable - 2 * zeta * w0 * dphi

    sub = max(1, int(np.ceil(2.0 * (w0 * h).max() / 0.3)))
    hh = h / sub
    gx0, gy0 = kappa[:, 0] * np.sin(theta[:, 0]), -g - kappa[:, 0] * np.cos(theta[:, 0])
    phi = np.arctan2(gx0, -gy0)
    dphi = np.zeros_like(phi)
    PHI, DPHI = np.empty_like(s), np.empty_like(s)
    PHI[:, 0], DPHI[:, 0] = phi, dphi
    for i in range(n - 1):
        for j in range(sub):
            f0, f1, f2 = j / sub, (j + 0.5) / sub, (j + 1) / sub
            k1p, k1v = dphi, phi_accel(i, f0, phi, dphi)
            k2p = dphi + 0.5 * hh * k1v
            k2v = phi_accel(i, f1, phi + 0.5 * hh * k1p, k2p)
            k3p = dphi + 0.5 * hh * k2v
            k3v = phi_accel(i, f1, phi + 0.5 * hh * k2p, k3p)
            k4p = dphi + hh * k3v
            k4v = phi_accel(i, f2, phi + hh * k3p, k4p)
            phi = phi + hh / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            dphi = dphi + hh / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        PHI[:, i + 1], DPHI[:, i + 1] = phi, dphi

    gx, gy = kappa * np.sin(theta), -g[:, None] - kappa * np.cos(theta)
    ex, ey = np.sin(PHI), -np.cos(PHI)
    tension = gx * ex + gy * ey + cable[:, None] * DPHI**2
    motor = np.sin(theta) - tension / g[:, None] * (ex * np.cos(theta) + ey * np.sin(theta))
    out = (s, kappa.copy(), np.degrees(PHI), tension / g[:, None] - 1.0, motor)
    if s.shape[0] == 1:
        out = tuple(a[0] for a in out)
    return Trace(*out)
