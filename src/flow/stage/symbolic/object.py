"""Stage I Analog Object construction for global curves and smooth sub-regimes."""

from __future__ import annotations

import numpy as np

from lib.gauge import GaugeSlice, make_gauge
from lib.object_field import MESH_M, AnalogObject, build_object

_MIN_SEGMENT_POINTS: int = 4
_BOUNDARY_TOL: float = 1e-9
_DEDUP_TOL: float = 1e-10


def ensure_object_compat(obj: AnalogObject) -> AnalogObject:
    """Ensure ``AnalogObject`` exposes ``noise_est`` expected by weak-form/ML consumers."""
    if not hasattr(obj, "noise_est"):
        obj.noise_est = float(obj.sigma_eps)  # type: ignore[attr-defined]
    return obj


def build(gauge: GaugeSlice, m: int = MESH_M) -> AnalogObject:
    """Build the continuous non-negative Analog Object and Valley on ``[0, 1]``."""
    return ensure_object_compat(build_object(gauge, m=m))


def build_segment_object(
    gauge: GaugeSlice,
    tau_lo: float,
    tau_hi: float,
    m: int = MESH_M,
    *,
    global_obj: AnalogObject | None = None,
) -> AnalogObject:
    """Build a local ``AnalogObject`` on ``[0, 1]`` for the sub-regime ``[tau_lo, tau_hi]``.

    Extracts dots inside ``[tau_lo, tau_hi]``, interpolates boundary or interior knots
    from the global ``AnalogObject`` when needed so the regime has at least 4 points,
    rescales timestamps to ``[0, 1]`` with ``infer_origin=False`` (preserving exact
    origin anchoring on the first segment when ``tau_lo == 0``), and constructs the
    local continuous object for per-regime Stage I inference and weak-form verification.
    """
    lo = float(tau_lo)
    hi = float(tau_hi)
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"Expected 0 <= tau_lo < tau_hi <= 1, got ({lo}, {hi}).")

    if lo <= _BOUNDARY_TOL and hi >= 1.0 - _BOUNDARY_TOL:
        if global_obj is not None and global_obj.m == m:
            return ensure_object_compat(global_obj)
        return build(gauge, m=m)

    mask = (gauge.tau >= lo - _BOUNDARY_TOL) & (gauge.tau <= hi + _BOUNDARY_TOL)
    seg_taus = list(np.clip(gauge.tau[mask], lo, hi).astype(np.float64))
    seg_yns = list(np.maximum(gauge.yn[mask], 0.0).astype(np.float64))

    g_obj: AnalogObject | None = (
        ensure_object_compat(global_obj) if global_obj is not None else None
    )

    def _eval_global(tau_val: float) -> float:
        nonlocal g_obj
        if g_obj is None:
            g_obj = build(gauge, m=m)
        return float(np.maximum(g_obj.eval(tau_val), 0.0))

    if not seg_taus or seg_taus[0] > lo + _BOUNDARY_TOL:
        val_lo = 0.0 if (lo <= _BOUNDARY_TOL and gauge.origin_anchored) else _eval_global(lo)
        seg_taus.insert(0, lo)
        seg_yns.insert(0, val_lo)
    elif lo <= _BOUNDARY_TOL and gauge.origin_anchored:
        seg_taus[0] = 0.0
        seg_yns[0] = 0.0

    if seg_taus[-1] < hi - _BOUNDARY_TOL:
        seg_taus.append(hi)
        seg_yns.append(_eval_global(hi))

    # Deduplicate near-identical timestamps while keeping endpoints exact.
    clean_t: list[float] = [seg_taus[0]]
    clean_y: list[float] = [seg_yns[0]]
    for tv, yv in zip(seg_taus[1:], seg_yns[1:], strict=True):
        if tv - clean_t[-1] > _DEDUP_TOL:
            clean_t.append(tv)
            clean_y.append(yv)
        else:
            clean_t[-1] = tv
            clean_y[-1] = yv

    # Ensure >= 4 points by bisecting the widest sub-interval using the global Object.
    while len(clean_t) < _MIN_SEGMENT_POINTS:
        gaps = [clean_t[i + 1] - clean_t[i] for i in range(len(clean_t) - 1)]
        widest = int(np.argmax(gaps))
        mid_tau = 0.5 * (clean_t[widest] + clean_t[widest + 1])
        clean_t.insert(widest + 1, mid_tau)
        clean_y.insert(widest + 1, _eval_global(mid_tau))

    span = hi - lo
    t_loc = (np.asarray(clean_t, dtype=np.float64) - lo) / span
    t_loc = np.clip(t_loc, 0.0, 1.0)
    t_loc[0] = 0.0
    t_loc[-1] = 1.0

    y_loc = np.maximum(np.asarray(clean_y, dtype=np.float64) * gauge.y_max, 0.0)
    if float(np.max(y_loc)) <= 0.0:
        # Degenerate flat-zero segment: lift by a negligible positive constant for valid gauge.
        y_loc = np.full_like(t_loc, 1e-12)

    seg_gauge = make_gauge(
        t_loc,
        y_loc,
        infer_origin=False,
        name=f"{gauge.name}[{lo:.3f},{hi:.3f}]",
        columns=gauge.columns,
    )
    return build(seg_gauge, m=m)
