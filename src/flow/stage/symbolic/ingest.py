"""Stage I ingestion: CSV and raw array loading into canonical G-gauge slices."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lib.gauge import GaugeSlice, make_gauge

TIME_COLUMN_NAMES: tuple[str, ...] = (
    "t",
    "time",
    "times",
    "hour",
    "hours",
    "h",
    "day",
    "days",
    "min",
    "minutes",
    "x",
)
_IGNORED_AUTO_COLUMNS: frozenset[str] = frozenset({"rownames", "rowname", "index", ""})


def _parse_float(value: str) -> float:
    try:
        return float(value.strip())
    except (AttributeError, TypeError, ValueError):
        return float("nan")


def from_arrays(
    t: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    name: str = "series",
    columns: tuple[str, str] = ("t", "y"),
    infer_origin: bool = True,
) -> GaugeSlice:
    """Validate raw ``(t, y)`` arrays and project them to a canonical ``GaugeSlice``."""
    return make_gauge(
        t,
        y,
        infer_origin=infer_origin,
        name=name,
        columns=columns,
    )


def load_csv(
    path: str | Path,
    time_col: str | None = None,
    value_col: str | None = None,
    *,
    infer_origin: bool = True,
) -> GaugeSlice:
    """Load a time-series CSV file into a validated, sorted ``GaugeSlice``.

    Auto-detects standard time columns (skipping ``rownames``), filters rows with
    missing/non-numeric entries in the chosen pair, sorts by timestamp, and
    enforces Axioms A1-A2 (non-negativity and strict forward time) via
    :func:`lib.gauge.make_gauge`.
    """
    csv_path = Path(path)
    raw_lines = csv_path.read_text(encoding="utf-8").splitlines()
    rows = [row for row in csv.reader(raw_lines) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"CSV file {csv_path} contains no non-empty rows.")

    first_row = rows[0]
    has_header = any(np.isnan(_parse_float(cell)) for cell in first_row if cell.strip())
    if has_header:
        header = [cell.strip() for cell in first_row]
        body = rows[1:]
    else:
        header = [f"c{i}" for i in range(len(first_row))]
        body = rows

    if not body:
        raise ValueError(f"CSV file {csv_path} contains no data rows.")

    cols: dict[str, np.ndarray] = {}
    for idx, col_name in enumerate(header):
        key = col_name
        if key in cols:
            key = f"{col_name}_{idx}"
        vals = np.array(
            [_parse_float(row[idx]) if idx < len(row) else float("nan") for row in body],
            dtype=np.float64,
        )
        cols[key] = vals

    numeric_cols = [
        col
        for col, vals in cols.items()
        if int(np.sum(np.isfinite(vals))) >= 2 and col.lower() not in _IGNORED_AUTO_COLUMNS
    ]
    if time_col is not None:
        if time_col not in cols:
            raise ValueError(f"time_col={time_col!r} not found in {list(cols.keys())}.")
        tc = time_col
    else:
        if not numeric_cols:
            raise ValueError(f"No numeric columns found in {csv_path}.")
        tc = next((c for c in numeric_cols if c.lower() in TIME_COLUMN_NAMES), numeric_cols[0])

    if value_col is not None:
        if value_col not in cols:
            raise ValueError(f"value_col={value_col!r} not found in {list(cols.keys())}.")
        vc = value_col
    else:
        remaining = [c for c in numeric_cols if c != tc]
        if not remaining:
            raise ValueError(f"Could not find a value column distinct from {tc!r} in {csv_path}.")
        vc = remaining[0]

    t_vals = cols[tc]
    y_vals = cols[vc]
    valid = np.isfinite(t_vals) & np.isfinite(y_vals)
    t_clean = t_vals[valid]
    y_clean = y_vals[valid]
    if t_clean.size == 0:
        raise ValueError(f"No finite ({tc}, {vc}) rows found in {csv_path}.")

    order = np.argsort(t_clean, kind="mergesort")
    t_sorted = t_clean[order]
    y_sorted = y_clean[order]

    return from_arrays(
        t_sorted,
        y_sorted,
        name=csv_path.stem,
        columns=(tc, vc),
        infer_origin=infer_origin,
    )
