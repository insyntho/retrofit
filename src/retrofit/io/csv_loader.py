"""CSV loader for sparse laboratory tables with optional inputs and replicates."""

import csv
import io
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from retrofit.io.contract import build_trace
from retrofit.types import TraceData

_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null"}


def _parse_float(cell: str | None) -> float:
    if cell is None:
        return float("nan")
    text = cell.strip()
    if text.lower() in _MISSING_TOKENS:
        return float("nan")
    return float(text)


def _open_csv_text(source: str | Path) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    if "\n" not in source and "\r" not in source:
        path = Path(source)
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return source


def load_csv_trace(
    source: str | Path,
    *,
    time_col: str | None = None,
    output_cols: str | Sequence[str] | None = None,
    input_cols: Sequence[str] | None = None,
    output_name: str | None = None,
) -> TraceData:
    """Parse a CSV file or text table into a validated TraceData object."""
    text = _open_csv_text(source)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV table has no header row")

    fields = [f.strip() for f in reader.fieldnames]
    rows = [{k.strip(): v for k, v in row.items() if k is not None} for row in reader]
    if not rows:
        raise ValueError("CSV table contains no data rows")

    if time_col is not None:
        if time_col not in fields:
            raise ValueError(f"Time column '{time_col}' not found in {fields}")
        resolved_t_col = time_col
    elif "time" in fields:
        resolved_t_col = "time"
    elif "t" in fields:
        resolved_t_col = "t"
    else:
        resolved_t_col = fields[0]

    resolved_in_cols = list(input_cols) if input_cols is not None else []
    for col in resolved_in_cols:
        if col not in fields:
            raise ValueError(f"Input column '{col}' not found in {fields}")
        if col == resolved_t_col:
            raise ValueError(f"Column '{col}' cannot be both time and input")

    if output_cols is None:
        resolved_out_cols = [
            col for col in fields if col != resolved_t_col and col not in resolved_in_cols
        ]
    elif isinstance(output_cols, str):
        resolved_out_cols = [output_cols]
    else:
        resolved_out_cols = list(output_cols)

    if not resolved_out_cols:
        raise ValueError("No output measurement columns identified")
    for col in resolved_out_cols:
        if col not in fields:
            raise ValueError(f"Output column '{col}' not found in {fields}")

    t_vals = np.array([_parse_float(r.get(resolved_t_col)) for r in rows], dtype=np.float64)
    y_vals = np.array(
        [[_parse_float(r.get(col)) for col in resolved_out_cols] for r in rows],
        dtype=np.float64,
    )
    in_dict = {
        col: np.array([_parse_float(r.get(col)) for r in rows], dtype=np.float64)
        for col in resolved_in_cols
    }

    resolved_name = output_name or resolved_out_cols[0]
    return build_trace(t_vals, y_vals, output_name=resolved_name, inputs=in_dict)
