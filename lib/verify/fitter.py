"""Bounded log-space optimizer and mandatory SciPy Radau verifier for candidate Objects."""

import numpy as np
from scipy.optimize import least_squares

from lib.curve.builder import Curve
from lib.objects.base import Object, ObjectBuild, integrate_ode
from lib.types import CandidateFit, FloatArray, TraceData
from lib.verify.metrics import check_sloppy_params, compute_aicc

_SIM_POINTS = 120
_HORIZON_MULT = 1.2
_STRING_FIT_POINTS = 32
_STRING_FIT_WEIGHT = 0.65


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
    """Fit ODE parameters to the continuous string + pin anchors, then verify via Radau."""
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

    t_str: FloatArray | None = None
    y_str: FloatArray | None = None
    if curve is not None:
        tau_q = np.linspace(0.0, 1.0, _STRING_FIT_POINTS, dtype=np.float64)
        t_str = trace.scale.to_t(tau_q)
        y_str = trace.scale.to_y(np.interp(tau_q, curve.time, curve.height))
        t_union, inv_idx = np.unique(np.concatenate([t_obs, t_str]), return_inverse=True)
        obs_sel = inv_idx[: t_obs.size]
        str_sel = inv_idx[t_obs.size :]
        pin_scale = 1.0 / (y_scale * np.sqrt(max(t_obs.size, 1)))
        str_scale = _STRING_FIT_WEIGHT / (y_scale * np.sqrt(max(t_str.size, 1)))
        n_res = t_obs.size + t_str.size

        def residuals(phi: FloatArray) -> FloatArray:
            theta = np.exp(phi)
            try:
                pred = _eval_trial(build, t_union, theta, y_scale)
            except Exception:
                return np.full(n_res, 1e6, dtype=np.float64)
            if not np.all(np.isfinite(pred)):
                return np.full(n_res, 1e6, dtype=np.float64)
            r_pin = (pred[obs_sel] - y_obs) * pin_scale
            r_str = (pred[str_sel] - y_str) * str_scale
            return np.concatenate([r_pin, r_str])
    else:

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

    # Retry from midpoint of log-bounds when initial residual is still large.
    err_check = (
        float(np.sqrt(np.sum(res.fun[: t_obs.size] ** 2)))
        if curve is not None
        else float(np.sqrt(np.mean(res.fun**2)))
    )
    if build.ode.fast_eval is not None and err_check > 0.06:
        phi_mid = 0.5 * (log_lo + log_hi)
        res2 = least_squares(
            residuals,
            phi_mid,
            bounds=(log_lo, log_hi),
            method="trf",
            x_scale="jac",
            max_nfev=max_nfev,
        )
        if float(res2.cost) < float(res.cost):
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
    if t_str is not None and y_str is not None:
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
