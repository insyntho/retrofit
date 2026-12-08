"""Bounded log-space optimizer and mandatory SciPy Radau verifier for candidate Objects."""

import numpy as np
from scipy.optimize import least_squares

from lib.curve.builder import Curve
from lib.objects.base import Object, ObjectBuild, integrate_ode
from lib.types import CandidateFit, FloatArray, TraceData
from lib.verify.metrics import check_sloppy_params, compute_aicc

_SIM_POINTS = 120
_HORIZON_MULT = 1.2


def _eval_trial(
    build: ObjectBuild,
    t_eval: FloatArray,
    theta: FloatArray,
    y_scale: float,
) -> FloatArray:
    if build.ode.fast_eval is not None:
        return build.ode.fast_eval(t_eval, theta)
    return integrate_ode(
        build.ode,
        t_eval,
        theta,
        rtol=1e-4,
        atol=1e-6 * max(y_scale, 1e-6),
        max_evals=1500,
    )


def fit_and_verify_object(
    obj: Object,
    trace: TraceData,
    curve: Curve | None = None,
    *,
    noise_std: float | None = None,
) -> CandidateFit | None:
    """Stage II: fit ODE parameters strictly to raw measurements and verify via SciPy Radau.

    ``curve`` is completely optional and used ONLY as a starting-point hint ``theta0`` (plus a
    passive read-only ``string_nrmse`` diagnostic). The optimizer objective, AICc, and sloppiness
    diagnostics depend strictly on the observed measurements ``(t_obs, y_obs)``.
    """
    build = obj.build_ode(trace, curve)
    t_obs = trace.t
    y_obs = trace.scale.to_y(trace.u_mean)
    y_scale = trace.scale.y_scale
    if noise_std is not None:
        raw_noise_var = float(noise_std) ** 2
    elif curve is not None:
        raw_noise_var = (float(curve.noise) * y_scale) ** 2
    elif trace.replicate_var is not None:
        raw_noise_var = float(trace.replicate_var) * (y_scale * y_scale)
    else:
        raw_noise_var = (0.02 * y_scale) ** 2
    if trace.replicate_var is None and noise_std is None:
        raw_noise_var = min(raw_noise_var, (0.07 * y_scale) ** 2)
    noise_var_y = max(raw_noise_var, (1e-3 * y_scale) ** 2)

    log_lo = np.log(build.lower)
    log_hi = np.log(build.upper)
    phi0 = np.clip(np.log(build.theta0), log_lo, log_hi)

    def residuals(phi: FloatArray) -> FloatArray:
        theta = np.exp(phi)
        try:
            pred = _eval_trial(build, t_obs, theta, y_scale)
        except Exception:
            return np.full_like(y_obs, 1e6)
        if not np.all(np.isfinite(pred)):
            return np.full_like(y_obs, 1e6)
        return (pred - y_obs) / y_scale

    max_nfev = 65 if build.ode.fast_eval is not None else 30
    res = least_squares(
        residuals,
        phi0,
        bounds=(log_lo, log_hi),
        method="trf",
        x_scale="jac",
        max_nfev=max_nfev,
    )
    best_phi = res.x
    best_cost = float(res.cost)

    # For analytic fast_eval ODEs, also try the log-bound midpoint (zero magic cutoff).
    if build.ode.fast_eval is not None:
        phi_mid = 0.5 * (log_lo + log_hi)
        res2 = least_squares(
            residuals,
            phi_mid,
            bounds=(log_lo, log_hi),
            method="trf",
            x_scale="jac",
            max_nfev=max_nfev,
        )
        if float(res2.cost) < best_cost:
            best_phi = res2.x

    theta_opt = np.exp(best_phi)
    t_end_sim = trace.scale.t0 + _HORIZON_MULT * max(trace.scale.t_span, 1e-6)
    t_sim = np.linspace(trace.scale.t0, t_end_sim, _SIM_POINTS, dtype=np.float64)
    final_atol = 1e-8 * max(y_scale, 1e-6)

    try:
        y_fit = integrate_ode(build.ode, t_obs, theta_opt, rtol=1e-6, atol=final_atol)
        y_sim = integrate_ode(build.ode, t_sim, theta_opt, rtol=1e-6, atol=final_atol)
    except Exception:
        return None

    if not (np.all(np.isfinite(y_fit)) and np.all(np.isfinite(y_sim))):
        return None

    err = y_fit - y_obs
    rss = float(np.sum(err * err))
    n_obs = t_obs.size
    n_params = theta_opt.size
    rmse = float(np.sqrt(rss / max(n_obs, 1)))
    nrmse = rmse / max(y_scale, 1e-9)
    if curve is not None:
        t_str = trace.scale.to_t(curve.time)
        y_str = trace.scale.to_y(curve.height)
        y_sim_str = np.interp(t_str, t_sim, y_sim)
        string_nrmse = float(np.sqrt(np.mean((y_sim_str - y_str) ** 2)) / max(y_scale, 1e-9))
    else:
        string_nrmse = nrmse
    dof = max(n_obs - n_params, 1)
    chi2_nu = rss / (dof * noise_var_y)
    aicc = compute_aicc(rss, n_obs, n_params, y_scale, noise_var_y)

    def safe_eval(th: FloatArray) -> FloatArray:
        return _eval_trial(build, t_obs, th, y_scale)

    sloppy = check_sloppy_params(
        safe_eval,
        theta_opt,
        build.lower,
        build.upper,
        build.ode.param_names,
        noise_var_y,
    )

    return CandidateFit(
        object_name=obj.name,
        param_names=build.ode.param_names,
        theta=theta_opt,
        y_fit=y_fit,
        t_sim=t_sim,
        y_sim=y_sim,
        rss=rss,
        rmse=rmse,
        nrmse=nrmse,
        chi2_nu=chi2_nu,
        aicc=aicc,
        akaike_weight=0.0,
        indistinguishable=False,
        sloppy_params=sloppy,
        antimony=build.to_antimony(theta_opt),
        string_nrmse=string_nrmse,
    )
