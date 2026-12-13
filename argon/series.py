"""Input: a time series of exact dots, put in the unit box.

Box time tau = (t - t0) / T in [0, 1]; box value (y - y0) / Y in [0, 1]. Every stage works in
the box; export maps back. Dots are exact truth: two different values at the same time are a
contradiction, so repeated times are rejected rather than averaged.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TIME_NAMES = ("t", "time", "times", "hour", "hours", "h", "day", "days", "min", "minutes", "x")
MIN_DOTS = 4


@dataclass(frozen=True)
class Series:
    t: np.ndarray
    y: np.ndarray
    name: str = "series"
    columns: tuple[str, str] = ("time", "value")

    @property
    def t0(self) -> float:
        return float(self.t[0])

    @property
    def T(self) -> float:
        return float(self.t[-1] - self.t[0])

    @property
    def y0(self) -> float:
        return float(self.y.min())

    @property
    def Y(self) -> float:
        return float(np.ptp(self.y)) or 1.0

    @property
    def tau(self) -> np.ndarray:
        return (self.t - self.t0) / self.T

    @property
    def v(self) -> np.ndarray:
        return (self.y - self.y0) / self.Y

    @property
    def n(self) -> int:
        return len(self.t)

    def time(self, tau) -> np.ndarray:
        return self.t0 + self.T * np.asarray(tau, float)

    def value(self, v) -> np.ndarray:
        return self.y0 + self.Y * np.asarray(v, float)

    def without(self, k: int) -> Series:
        keep = np.arange(self.n) != k
        return Series(self.t[keep], self.y[keep], f"{self.name}-{k}", self.columns)


def from_arrays(t, y, name: str = "series", columns=("time", "value")) -> Series:
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    if np.any(np.diff(t) == 0):
        raise ValueError(f"{name}: two dots share a time; exact dots cannot disagree")
    if len(t) < MIN_DOTS:
        raise ValueError(f"{name}: need at least {MIN_DOTS} dots, got {len(t)}")
    return Series(t, y, name, tuple(columns))


def load_csv(path, time_col: str | None = None, value_col: str | None = None) -> Series:
    rows = [r for r in csv.reader(Path(path).read_text().splitlines()) if any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    cols = {
        h: np.array([_num(r[i]) if i < len(r) else np.nan for r in rows[1:]])
        for i, h in enumerate(header)
    }
    numeric = [h for h, v in cols.items() if np.isfinite(v).sum() >= 2 and h.lower() != "rownames"]
    tc = time_col or next((h for h in numeric if h.lower() in TIME_NAMES), numeric[0])
    vc = value_col or next(h for h in numeric if h != tc)
    return from_arrays(cols[tc], cols[vc], Path(path).stem, (tc, vc))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan
