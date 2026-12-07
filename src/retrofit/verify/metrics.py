"""Statistical verification metrics: AICc, Akaike weights, SVD identifiability, next t*."""

from collections.abc import Callable, Sequence

import numpy as np

from retrofit.types import CandidateFit, FloatArray, TraceData


def _max_val_jump_t(trace: TraceData | None) -> float | None:
    """Midpoint of the observed time gap with the largest absolute signal jump."""
    if trace is None or trace.t.size < 2:
        return None
    k = int(np.argmax(np.abs(np.diff(trace.u_mean))))
    return 0.5 * float(trace.t[k] + trace.t[k + 1])


def compute_aicc(
    rss: float,
    n_obs: int,
    n_params: int,
    y_scale: float,
    noise_var_y: float,
) -> float:
    """Compute small-sample AICc with a numerical noise floor to preserve Occam's razor.

    Returns ``inf`` when ``n_obs - (n_params + 1) - 1 <= 0`` (Hurvich & Tsai correction
    denominator is non-positive, so AICc is undefined).
    """
    k = n_params + 1
    denom = n_obs - k - 1
    if denom <= 0:
        return float("inf")
    var_floor = max(noise_var_y * 0.1, (1e-3 * y_scale) ** 2)
    eff_mse = max(rss / max(n_obs, 1), var_floor)
    aic = n_obs * float(np.log(eff_mse)) + 2.0 * k
    penalty = (2.0 * k * (k + 1.0)) / denom
    return float(aic + penalty)


def compute_akaike_weights(aicc_values: Sequence[float]) -> FloatArray:
    """Convert AICc values into normalized Akaike model probabilities."""
    if not aicc_values:
        return np.array([], dtype=np.float64)
    arr = np.asarray(aicc_values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.ones_like(arr) / arr.size
    min_val = float(np.min(arr[finite]))
    raw = np.zeros_like(arr)
    deltas = arr[finite] - min_val
    raw[finite] = np.exp(-0.5 * np.clip(deltas, 0.0, 100.0))
    total = float(np.sum(raw))
    return raw / total if total > 0.0 else np.ones_like(raw) / raw.size


def check_sloppy_params(
    eval_fn: Callable[[FloatArray], FloatArray],
    theta_opt: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    param_names: Sequence[str],
    noise_var_y: float,
) -> tuple[str, ...]:
    """Identify coupled or unidentifiable parameters via log-Jacobian SVD."""
    p = theta_opt.size
    if p == 0:
        return ()

    phi = np.log(np.clip(theta_opt, lower, upper))
    log_lo = np.log(lower)
    log_hi = np.log(upper)
    h = 1e-4

    cols: list[FloatArray] = []
    for j in range(p):
        step = min(h, 0.25 * max(float(log_hi[j] - log_lo[j]), 1e-6))
        phi_p = phi.copy()
        phi_m = phi.copy()
        phi_p[j] = min(phi[j] + step, float(log_hi[j]))
        phi_m[j] = max(phi[j] - step, float(log_lo[j]))
        denom = max(float(phi_p[j] - phi_m[j]), 1e-9)
        y_p = eval_fn(np.exp(phi_p))
        y_m = eval_fn(np.exp(phi_m))
        cols.append((y_p - y_m) / denom)

    jac = np.column_stack(cols)
    if not np.all(np.isfinite(jac)) or jac.size == 0:
        return tuple(param_names)

    _, svals, vt = np.linalg.svd(jac, full_matrices=False)
    if svals.size == 0 or svals[0] <= 1e-12:
        return tuple(param_names)

    noise_thresh = 1.5 * float(np.sqrt(max(noise_var_y, 1e-12)))
    rel_thresh = 0.02 * float(svals[0])
    crit = max(rel_thresh, min(noise_thresh, 0.1 * float(svals[0])))

    sloppy: set[str] = set()
    for sv, vec in zip(svals, vt, strict=True):
        if float(sv) < crit:
            for name, loading in zip(param_names, vec, strict=True):
                if abs(float(loading)) >= 0.40:
                    sloppy.add(name)

    return tuple(name for name in param_names if name in sloppy)


def compute_next_sample_t(
    candidates: Sequence[CandidateFit],
    *,
    trace: TraceData | None = None,
) -> tuple[float | None, str]:
    """Recommend next sampling timestamp t*.

    Uses weighted trajectory divergence whenever at least two plausible models compete, and
    falls back to the midpoint of the largest observed value jump when a single model wins or
    no model matches (parameter / gap refinement).
    """
    fallback_t = _max_val_jump_t(trace)
    if len(candidates) < 2:
        if fallback_t is not None:
            return fallback_t, "Largest unmeasured jump (parameter refinement)"
        return None, "Single candidate; no competing structure to separate"

    has_undef = any(not np.isfinite(c.aicc) and c.akaike_weight > 0.0 for c in candidates)
    if has_undef:
        plausible = [c for c in candidates if c.akaike_weight > 0.0 and c.nrmse <= 0.14][:4]
        w_arr = np.asarray([c.akaike_weight for c in plausible], dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        weights = w_arr / w_sum if w_sum > 0.0 else np.ones_like(w_arr) / max(w_arr.size, 1)
    else:
        min_aicc = candidates[0].aicc
        plausible = [
            c
            for c in candidates
            if np.isfinite(c.aicc) and (c.aicc - min_aicc) <= 10.0 and c.nrmse <= 0.14
        ][:4]
        weights = compute_akaike_weights([c.aicc for c in plausible])

    if len(plausible) < 2:
        if fallback_t is not None:
            return (
                fallback_t,
                f"Largest unmeasured jump ({candidates[0].object_name} already separated)",
            )
        return (
            None,
            f"{candidates[0].object_name} strongly separated (no runner-up within ΔAICc ≤ 10)",
        )

    y_mat = np.stack([c.y_sim for c in plausible], axis=0)
    y_mean = np.sum(weights[:, None] * y_mat, axis=0)
    divergence = np.sum(weights[:, None] * (y_mat - y_mean[None, :]) ** 2, axis=0)

    t_sim = plausible[0].t_sim
    if float(np.max(divergence)) <= 1e-12:
        if fallback_t is not None:
            return fallback_t, "Largest unmeasured jump (top candidates overlap)"
        return None, "Top candidates produce identical trajectories"

    best_idx = int(np.argmax(divergence))
    t_star = float(t_sim[best_idx])
    lead = plausible[0].object_name
    runner = plausible[1].object_name
    if has_undef:
        reason = f"Underdetermined between {lead} and {runner} (too few dots for AICc)"
    elif (plausible[1].aicc - plausible[0].aicc) <= 2.0:
        reason = f"Resolves close tie between {lead} and {runner}"
    else:
        reason = f"Max divergence between {lead} and {runner}"
    return t_star, reason
