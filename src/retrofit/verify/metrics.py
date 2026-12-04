"""Statistical verification metrics: AICc, Akaike weights, SVD identifiability, next t*."""

from collections.abc import Callable, Sequence

import numpy as np

from retrofit.types import CandidateFit, FloatArray


def compute_aicc(
    rss: float,
    n_obs: int,
    n_params: int,
    y_scale: float,
    noise_var_y: float,
) -> float:
    """Compute small-sample AICc with a numerical noise floor to preserve Occam's razor."""
    var_floor = max(noise_var_y * 0.1, (1e-3 * y_scale) ** 2)
    eff_mse = max(rss / max(n_obs, 1), var_floor)
    k = n_params + 1
    aic = n_obs * float(np.log(eff_mse)) + 2.0 * k
    penalty = (2.0 * k * (k + 1.0)) / max(n_obs - k - 1, 1)
    return float(aic + penalty)


def compute_akaike_weights(aicc_values: Sequence[float]) -> FloatArray:
    """Convert AICc values into normalized Akaike model probabilities."""
    if not aicc_values:
        return np.array([], dtype=np.float64)
    arr = np.asarray(aicc_values, dtype=np.float64)
    deltas = arr - float(np.min(arr))
    raw = np.exp(-0.5 * np.clip(deltas, 0.0, 100.0))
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


def compute_next_sample_t(candidates: Sequence[CandidateFit]) -> tuple[float | None, str]:
    """Recommend next sampling timestamp t* maximizing Akaike-weighted divergence."""
    if len(candidates) < 2:
        return None, "Single candidate; no competing structure to separate"

    min_aicc = candidates[0].aicc
    plausible = [c for c in candidates if (c.aicc - min_aicc) <= 10.0 and c.nrmse <= 0.14][:4]
    if len(plausible) < 2:
        return (
            None,
            f"{candidates[0].object_name} strongly separated (no runner-up within ΔAICc ≤ 10)",
        )

    weights = compute_akaike_weights([c.aicc for c in plausible])
    y_mat = np.stack([c.y_sim for c in plausible], axis=0)
    y_mean = np.sum(weights[:, None] * y_mat, axis=0)
    divergence = np.sum(weights[:, None] * (y_mat - y_mean[None, :]) ** 2, axis=0)

    t_sim = plausible[0].t_sim
    if float(np.max(divergence)) <= 1e-12:
        return None, "Top candidates produce identical trajectories"

    best_idx = int(np.argmax(divergence))
    t_star = float(t_sim[best_idx])
    lead = plausible[0].object_name
    runner = plausible[1].object_name
    if (plausible[1].aicc - plausible[0].aicc) <= 2.0:
        reason = f"Resolves close tie between {lead} and {runner}"
    else:
        reason = f"Max divergence between {lead} and {runner}"
    return t_star, reason
