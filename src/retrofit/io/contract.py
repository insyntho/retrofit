"""Sparse observation contract and zero-preserving normalization."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from retrofit.types import FloatArray, ScaleTransform, TraceData

_MIN_POINTS = 6
_NEG_TOL = -1e-9


def _coerce_y(y: ArrayLike, n_rows: int) -> FloatArray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(f"y must be 1D or 2D, got {arr.ndim}D")
    if arr.shape[0] != n_rows:
        raise ValueError(f"y row count ({arr.shape[0]}) must match t length ({n_rows})")
    if arr.shape[1] == 0:
        raise ValueError("y must have at least one measurement column")
    return arr


def _coerce_inputs(
    inputs: Mapping[str, ArrayLike] | None,
    n_rows: int,
    keep_mask: np.ndarray,
) -> dict[str, FloatArray]:
    if not inputs:
        return {}
    out: dict[str, FloatArray] = {}
    for name, values in inputs.items():
        if not name or not name.strip():
            raise ValueError("Input variable names must be non-empty")
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != n_rows:
            raise ValueError(f"Input '{name}' must be 1D with length {n_rows}")
        kept = arr[keep_mask]
        finite_vals = kept[np.isfinite(kept)]
        if np.any(finite_vals < _NEG_TOL):
            raise ValueError(f"Input '{name}' contains negative concentrations")
        kept = np.where((kept < 0.0) & np.isfinite(kept), 0.0, kept)
        out[name] = kept
    return out


def build_trace(
    t: ArrayLike,
    y: ArrayLike,
    output_name: str = "Y",
    inputs: Mapping[str, ArrayLike] | None = None,
) -> TraceData:
    """Validate sparse time-series measurements and apply zero-preserving scale normalization."""
    if not output_name or not output_name.strip():
        raise ValueError("output_name must be non-empty")

    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError(f"t must be 1D, got {t_arr.ndim}D")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t must contain only finite timestamps")
    if t_arr.size < _MIN_POINTS:
        raise ValueError(f"At least {_MIN_POINTS} timestamps are required, got {t_arr.size}")
    if not np.all(np.diff(t_arr) > 0.0):
        raise ValueError("t must be strictly increasing")

    y_arr = _coerce_y(y, t_arr.size)
    finite_y = np.isfinite(y_arr)
    if np.any(y_arr[finite_y] < _NEG_TOL):
        raise ValueError("y cannot contain negative concentrations")

    keep_mask = np.any(finite_y, axis=1)
    n_valid = int(np.sum(keep_mask))
    if n_valid < _MIN_POINTS:
        raise ValueError(f"At least {_MIN_POINTS} measured rows are required, got {n_valid}")

    t_kept = t_arr[keep_mask]
    y_kept = y_arr[keep_mask].copy()
    neg_eps = np.isfinite(y_kept) & (y_kept < 0.0)
    y_kept[neg_eps] = 0.0

    t0 = float(t_kept[0])
    t_span = float(t_kept[-1] - t0)
    y_max = float(np.nanmax(y_kept))
    y_scale = y_max if y_max > 0.0 else 1.0
    scale = ScaleTransform(t0=t0, t_span=t_span, y_scale=y_scale)

    tau = scale.to_tau(t_kept)
    u = scale.to_u(y_kept)
    obs_counts = np.sum(np.isfinite(u), axis=1).astype(np.int64)
    u_mean = np.nanmean(u, axis=1)

    replicate_var: float | None = None
    multi_mask = obs_counts >= 2
    if np.any(multi_mask):
        residuals = u[multi_mask] - u_mean[multi_mask, None]
        df = int(np.sum(obs_counts[multi_mask] - 1))
        ss_within = float(np.nansum(residuals * residuals))
        replicate_var = ss_within / df

    clean_inputs = _coerce_inputs(inputs, t_arr.size, keep_mask)
    return TraceData(
        t=t_kept,
        tau=tau,
        y_raw=y_kept,
        u_mean=u_mean,
        obs_counts=obs_counts,
        replicate_var=replicate_var,
        scale=scale,
        output_name=output_name.strip(),
        inputs=clean_inputs,
    )
