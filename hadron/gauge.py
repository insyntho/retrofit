"""Gauge geometry for sparse positive-quadrant time series.

Implements:
- Axiom A1: Positive quadrant (t >= 0, y >= 0).
- Axiom A2: Strict forward time (t[i + 1] > t[i]).
- Axiom A3: Positive dilation group G = R_{>0} x R_{>0} acting by (t, y) -> (lam*t, mu*y).
- Axiom A4: Origin-anchor dichotomy (O_{00} anchor vs. free initial condition).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaugeSlice:
    """Dimensionless canonical gauge slice of a positive-quadrant time series.

    All coordinates ``(tau, yn)`` live in ``[0, 1] x [0, 1]`` and are strictly
    invariant under positive axis dilations ``(t, y) -> (lam * t, mu * y)``.
    """

    t_raw: np.ndarray
    y_raw: np.ndarray
    t: np.ndarray
    y: np.ndarray
    tau: np.ndarray
    yn: np.ndarray
    t_max: float
    y_max: float
    origin_anchored: bool
    name: str = "series"
    columns: tuple[str, str] = ("t", "y")

    @property
    def n_raw(self) -> int:
        """Number of raw measured observations."""
        return int(self.t_raw.shape[0])

    @property
    def n_total(self) -> int:
        """Number of effective points (including any inferred origin anchor)."""
        return int(self.t.shape[0])

    @property
    def origin_prepended(self) -> bool:
        """True if ``(0, 0)`` was inferred and prepended to the raw series."""
        return self.n_total > self.n_raw

    @property
    def tau_raw(self) -> np.ndarray:
        """Dimensionless timestamps corresponding to raw measured observations."""
        return self.t_raw / self.t_max

    @property
    def yn_raw(self) -> np.ndarray:
        """Dimensionless values corresponding to raw measured observations."""
        return self.y_raw / self.y_max

    def to_t(self, tau: float | np.ndarray) -> np.ndarray:
        """Map dimensionless time ``tau`` back to physical time ``t``."""
        return np.asarray(tau, dtype=np.float64) * self.t_max

    def to_y(self, yn: float | np.ndarray) -> np.ndarray:
        """Map dimensionless value ``yn`` back to physical value ``y``."""
        return np.asarray(yn, dtype=np.float64) * self.y_max

    def to_tau(self, t: float | np.ndarray) -> np.ndarray:
        """Map physical time ``t`` to dimensionless time ``tau``."""
        return np.asarray(t, dtype=np.float64) / self.t_max

    def to_yn(self, y: float | np.ndarray) -> np.ndarray:
        """Map physical value ``y`` to dimensionless value ``yn``."""
        return np.asarray(y, dtype=np.float64) / self.y_max

    def invariants_dim(self) -> int:
        """Exact orbit-stabilizer dimension of the G-invariant configuration space.

        With ``N = n_total`` effective points under ``G = R_{>0} x R_{>0}``:
        - ``2*N - 4`` if ``origin_anchored`` and ``N >= 2``
        - ``2*N - 3`` if ``t[0] == 0`` and ``y[0] > 0`` and ``N >= 2``
        - ``2*N - 2`` if ``t[0] > 0`` and ``N >= 1``
        - ``0`` if ``N <= 1``
        """
        n = self.n_total
        if n <= 1:
            return 0
        if self.origin_anchored:
            return max(0, 2 * n - 4)
        if self.t[0] == 0.0 and self.y[0] > 0.0:
            return max(0, 2 * n - 3)
        return max(0, 2 * n - 2)

    def strata(self) -> list[str]:
        """Return per-dot G-orbit stratum tag in ``{'O_00', 'O_0+', 'O_+0', 'O_++'}``."""
        tags: list[str] = []
        for ti, yi in zip(self.t, self.y, strict=True):
            t_zero = ti == 0.0
            y_zero = yi == 0.0
            if t_zero and y_zero:
                tags.append("O_00")
            elif t_zero:
                tags.append("O_0+")
            elif y_zero:
                tags.append("O_+0")
            else:
                tags.append("O_++")
        return tags


def make_gauge(
    t: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    infer_origin: bool = True,
    name: str = "series",
    columns: tuple[str, str] = ("t", "y"),
) -> GaugeSlice:
    """Validate raw ``(t, y)`` observations and project to the canonical G-gauge slice.

    Parameters
    ----------
    t, y:
        1D sequences of finite non-negative numbers with strictly increasing ``t``.
    infer_origin:
        If ``True`` and ``t[0] > 0``, prepends the origin anchor ``(0.0, 0.0)``
        per Axiom A4.
    name:
        Identifier for the series.
    columns:
        2-tuple of column names ``(t_name, y_name)``.

    Raises
    ------
    ValueError
        If inputs violate finiteness, Axioms A1-A2 (negative values or non-strictly
        increasing timestamps), minimum sample size, or positive extent requirements.
    """
    t_raw = np.array(t, dtype=np.float64, copy=True)
    y_raw = np.array(y, dtype=np.float64, copy=True)

    if t_raw.ndim != 1 or y_raw.ndim != 1:
        raise ValueError("t and y must be 1D arrays.")
    if t_raw.shape[0] != y_raw.shape[0]:
        raise ValueError(f"t and y must have equal length, got {len(t_raw)} and {len(y_raw)}.")
    if t_raw.shape[0] == 0:
        raise ValueError("t and y must be non-empty.")

    if not (np.all(np.isfinite(t_raw)) and np.all(np.isfinite(y_raw))):
        raise ValueError("t and y must contain only finite values.")

    if np.any(t_raw < 0.0):
        raise ValueError("Axiom A1 violation: negative timestamp detected in t.")
    if np.any(y_raw < 0.0):
        raise ValueError("Axiom A1 violation: negative value detected in y.")

    # Canonicalize -0.0 to +0.0 without altering positive values.
    t_raw = np.where(t_raw == 0.0, 0.0, t_raw)
    y_raw = np.where(y_raw == 0.0, 0.0, y_raw)

    if t_raw.shape[0] > 1 and np.any(np.diff(t_raw) <= 0.0):
        raise ValueError("Axiom A2 violation: timestamps t must be strictly increasing.")

    if len(columns) != 2:
        raise ValueError("columns must be a 2-tuple of column names.")
    cols = (str(columns[0]), str(columns[1]))

    if t_raw[0] > 0.0 and infer_origin:
        t_eff = np.concatenate((np.array([0.0], dtype=np.float64), t_raw))
        y_eff = np.concatenate((np.array([0.0], dtype=np.float64), y_raw))
        origin_anchored = True
    else:
        t_eff = t_raw.copy()
        y_eff = y_raw.copy()
        origin_anchored = bool(t_raw[0] == 0.0 and y_raw[0] == 0.0)

    if t_eff.shape[0] < 3:
        raise ValueError(
            f"Need at least 3 effective points (got {t_eff.shape[0]} from {t_raw.shape[0]} raw)."
        )

    t_max = float(t_eff[-1])
    y_max = float(np.max(y_eff))
    if t_max <= 0.0:
        raise ValueError("t_max must be strictly positive.")
    if y_max <= 0.0:
        raise ValueError("y_max must be strictly positive.")

    tau = t_eff / t_max
    yn = y_eff / y_max

    return GaugeSlice(
        t_raw=t_raw,
        y_raw=y_raw,
        t=t_eff,
        y=y_eff,
        tau=tau,
        yn=yn,
        t_max=t_max,
        y_max=y_max,
        origin_anchored=origin_anchored,
        name=str(name),
        columns=cols,
    )
