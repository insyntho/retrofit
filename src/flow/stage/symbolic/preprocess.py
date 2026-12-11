"""CSV -> sorted, de-duplicated dots, normalised to the unit box."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TIME_NAMES = ("t", "time", "times", "hour", "hours", "h", "day", "days", "min", "minutes", "x")


@dataclass
class Series:
    t: np.ndarray
    y: np.ndarray
    t0: float
    T: float
    y0: float
    Y: float
    name: str = "series"
    columns: tuple[str, str] = ("t", "y")
    meta: dict = field(default_factory=dict)

    @property
    def tn(self):
        return (self.t - self.t0) / self.T

    @property
    def yn(self):
        return (self.y - self.y0) / self.Y

    def to_t(self, tn):
        return self.t0 + self.T * np.asarray(tn)

    def to_y(self, yn):
        return self.y0 + self.Y * np.asarray(yn)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_csv(path, time_col: str | None = None, value_col: str | None = None) -> Series:
    rows = list(csv.reader(Path(path).read_text().splitlines()))
    rows = [r for r in rows if any(c.strip() for c in r)]
    header = rows[0] if np.isnan(_num(rows[0][0])) else [f"c{i}" for i in range(len(rows[0]))]
    body = rows[1:] if header is rows[0] else rows
    cols = {
        h.strip(): np.array([_num(r[i]) if i < len(r) else np.nan for r in body])
        for i, h in enumerate(header)
    }
    numeric = [h for h, v in cols.items() if np.isfinite(v).sum() >= 2 and h.lower() != "rownames"]
    tc = time_col or next((h for h in numeric if h.lower() in TIME_NAMES), numeric[0])
    vc = value_col or next(h for h in numeric if h != tc)
    return from_arrays(cols[tc], cols[vc], Path(path).stem, (tc, vc))


def from_arrays(t, y, name="series", columns=("t", "y")) -> Series:
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    ut, inv = np.unique(t, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    if len(ut) < 3:
        raise ValueError(f"{name}: need at least 3 distinct time points, got {len(ut)}")
    T = ut[-1] - ut[0]
    Y = np.ptp(uy) or 1.0
    return Series(ut, uy, float(ut[0]), float(T), float(uy.min()), float(Y), name, columns)
