"""Exact ODE recipes, special cases, ideal feature boxes, and hard negatives for all 11 Types."""

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import wrightomega

from retrofit.curve.builder import Curve
from retrofit.generator.types import FeatureBox, InvalidReason, ShapeType
from retrofit.objects.coupled import DampedWave, _bateman_eval
from retrofit.types import FloatArray

CONFUSABLE_NEIGHBORS: dict[ShapeType, tuple[ShapeType, ...]] = {
    ShapeType.LINEAR: (ShapeType.SQRT, ShapeType.EXPONENTIAL, ShapeType.LOG),
    ShapeType.EXPONENTIAL: (ShapeType.BIEXPONENTIAL, ShapeType.MICHAELIS_MENTEN, ShapeType.LOG),
    ShapeType.BIEXPONENTIAL: (ShapeType.EXPONENTIAL, ShapeType.MICHAELIS_MENTEN, ShapeType.PULSE),
    ShapeType.MICHAELIS_MENTEN: (
        ShapeType.EXPONENTIAL,
        ShapeType.BIEXPONENTIAL,
        ShapeType.LINEAR,
    ),
    ShapeType.LOGISTIC: (ShapeType.GOMPERTZ, ShapeType.HILL, ShapeType.EXPONENTIAL),
    ShapeType.GOMPERTZ: (ShapeType.LOGISTIC, ShapeType.HILL, ShapeType.MICHAELIS_MENTEN),
    ShapeType.HILL: (ShapeType.LOGISTIC, ShapeType.GOMPERTZ, ShapeType.PULSE),
    ShapeType.SQRT: (ShapeType.LOG, ShapeType.EXPONENTIAL, ShapeType.LINEAR),
    ShapeType.LOG: (ShapeType.SQRT, ShapeType.EXPONENTIAL, ShapeType.MICHAELIS_MENTEN),
    ShapeType.PULSE: (ShapeType.DAMPED_WAVE, ShapeType.BIEXPONENTIAL, ShapeType.LOGISTIC),
    ShapeType.DAMPED_WAVE: (ShapeType.PULSE, ShapeType.HILL, ShapeType.LOGISTIC),
}


def _solve_hill_all(
    t_obs: FloatArray,
    t_dense: FloatArray,
    *,
    y0: float,
    kb: float,
    v_max: float,
    k_half: float,
    n_coeff: float,
    decay: float,
) -> tuple[FloatArray, FloatArray]:
    t_all = np.unique(np.concatenate([t_obs, t_dense]))

    def rhs(_t: float, s: FloatArray) -> FloatArray:
        y_pos = max(float(s[0]), 0.0)
        yn = y_pos**n_coeff
        rate = kb + v_max * yn / (k_half**n_coeff + yn) - decay * y_pos
        return np.array([rate], dtype=np.float64)

    def jac(_t: float, s: FloatArray) -> FloatArray:
        y_pos = max(float(s[0]), 0.0)
        kn = k_half**n_coeff
        yn = y_pos**n_coeff
        ynm1 = y_pos ** (n_coeff - 1.0) if y_pos > 0.0 else 0.0
        denom = kn + yn
        return np.array([[v_max * n_coeff * kn * ynm1 / (denom * denom) - decay]], dtype=np.float64)

    sol = solve_ivp(
        rhs,
        (float(t_all[0]), float(t_all[-1])),
        np.array([y0], dtype=np.float64),
        t_eval=t_all,
        method="Radau",
        jac=jac,
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success or sol.y.shape[1] != t_all.size:
        raise RuntimeError(f"Hill Radau integration failed: {sol.message}")

    y_all = np.maximum(sol.y[0], 0.0)
    return y_all[np.searchsorted(t_all, t_obs)], y_all[np.searchsorted(t_all, t_dense)]


def _solve_damped_lv_all(
    t_obs: FloatArray,
    t_dense: FloatArray,
    *,
    y0: float,
    x0: float,
    r: float,
    k_cap: float,
    a: float,
    d: float,
) -> tuple[FloatArray, FloatArray]:
    t_all = np.unique(np.concatenate([t_obs, t_dense]))
    th = np.array([y0, x0, r, k_cap, a, d], dtype=np.float64)
    sol = solve_ivp(
        lambda t, s: DampedWave._rhs(t, s, th),
        (float(t_all[0]), float(t_all[-1])),
        np.array([y0, x0], dtype=np.float64),
        t_eval=t_all,
        method="Radau",
        jac=lambda t, s: DampedWave._jac(t, s, th),
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success or sol.y.shape[1] != t_all.size:
        raise RuntimeError(f"DampedWave Radau integration failed: {sol.message}")

    y_all = np.maximum(sol.y[0], 0.0)
    return y_all[np.searchsorted(t_all, t_obs)], y_all[np.searchsorted(t_all, t_dense)]


def _window_05_95(tau_dense: FloatArray, y_dense: FloatArray) -> tuple[float, float, float]:
    """Return [tau_start, tau_end, tau_inflect] covering 5%-95% of monotonic transition."""
    y_lo = float(np.min(y_dense))
    y_hi = float(np.max(y_dense))
    span_y = max(y_hi - y_lo, 1e-12)
    prog = (y_dense - y_lo) / span_y
    if float(y_dense[-1]) < float(y_dense[0]):
        prog = 1.0 - prog

    active = np.flatnonzero((prog >= 0.05) & (prog <= 0.95))
    if active.size >= 2:
        t0 = float(tau_dense[int(active[0])])
        t1 = float(tau_dense[int(active[-1])])
    else:
        t0, t1 = 0.0, 1.0

    # Ensure box has sensible minimum width for sparse sampling
    if t1 - t0 < 0.22:
        mid = 0.5 * (t0 + t1)
        t0 = max(0.0, mid - 0.14)
        t1 = min(1.0, mid + 0.14)

    dy = np.abs(np.gradient(y_dense, tau_dense, edge_order=2))
    tau_inf = float(tau_dense[int(np.argmax(dy))])
    return t0, t1, tau_inf


def sample_truth_recipe(
    shape_type: ShapeType,
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
) -> dict[str, Any]:
    """Sample exact analytical/ODE parameters, clean curves, and ideal box bounds for one Type."""
    t0 = float(t_obs[0])
    span = max(float(t_obs[-1] - t0), 1e-6)
    dt_obs = t_obs - t0
    dt_den = t_dense - t0
    tau_dense = dt_den / span

    if shape_type is ShapeType.LINEAR:
        roll = float(rng.random())
        if roll < 0.42:
            variant = "rising"
            y0 = float(rng.uniform(0.05, 0.45))
            k0 = float(rng.uniform(0.6, 3.0)) / span
            y_obs = y0 + k0 * dt_obs
            y_den = y0 + k0 * dt_den
            params = {"y0": y0, "k0": k0}
            raw_boxes = [(ShapeType.LINEAR, 0.0, 1.0, 0.5)]
        elif roll < 0.80:
            variant = "falling"
            y0 = float(rng.uniform(1.2, 4.0))
            k0 = float(rng.uniform(0.35, 0.85)) * y0 / span
            y_obs = np.maximum(y0 - k0 * dt_obs, 0.0)
            y_den = np.maximum(y0 - k0 * dt_den, 0.0)
            params = {"y0": y0, "k0": -k0}
            raw_boxes = [(ShapeType.LINEAR, 0.0, 1.0, 0.5)]
        else:
            variant = "delayed-ramp"
            y0 = float(rng.uniform(0.08, 0.30))
            tau_on = float(rng.uniform(0.18, 0.42))
            k0 = float(rng.uniform(1.2, 3.2)) / (span * (1.0 - tau_on))
            y_obs = y0 + k0 * np.maximum(dt_obs - tau_on * span, 0.0)
            y_den = y0 + k0 * np.maximum(dt_den - tau_on * span, 0.0)
            params = {"y0": y0, "k0": k0, "tau_onset": tau_on}
            raw_boxes = [(ShapeType.LINEAR, tau_on, 1.0, 0.5 * (tau_on + 1.0))]
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": params,
            "variant": variant,
            "raw_boxes": raw_boxes,
        }

    if shape_type is ShapeType.EXPONENTIAL:
        k = float(rng.uniform(1.5, 7.5)) / span
        if rng.random() < 0.55:
            variant = "pure-decay"
            y0 = float(rng.uniform(1.0, 5.0))
            y_obs = y0 * np.exp(-k * dt_obs)
            y_den = y0 * np.exp(-k * dt_den)
            params = {"y0": y0, "k1": k}
        else:
            variant = "approach-equilibrium"
            y0 = float(rng.uniform(0.02, 0.30))
            y_ss = y0 + float(rng.uniform(0.9, 3.2))
            y_obs = y0 * np.exp(-k * dt_obs) + y_ss * (1.0 - np.exp(-k * dt_obs))
            y_den = y0 * np.exp(-k * dt_den) + y_ss * (1.0 - np.exp(-k * dt_den))
            params = {"y0": y0, "y_ss": y_ss, "k": k}
        tau_95 = min(1.0, max(0.32, 3.0 / (k * span)))
        tau_half = min(tau_95, math.log(2.0) / (k * span))
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": params,
            "variant": variant,
            "raw_boxes": [(ShapeType.EXPONENTIAL, 0.0, tau_95, tau_half)],
        }

    if shape_type is ShapeType.BIEXPONENTIAL:
        y0 = float(rng.uniform(1.2, 5.0))
        beta = float(rng.uniform(0.35, 1.7)) / span
        ratio_ab = float(rng.uniform(5.0, 18.0))
        alpha = beta * ratio_ab
        k3 = float(rng.uniform(beta + 0.15 * (alpha - beta), alpha - 0.15 * (alpha - beta)))
        variant = "sharp-elbow" if ratio_ab >= 10.0 else "two-phase-clearance"
        y_obs = (
            y0
            * ((alpha - k3) * np.exp(-alpha * dt_obs) + (k3 - beta) * np.exp(-beta * dt_obs))
            / (alpha - beta)
        )
        y_den = (
            y0
            * ((alpha - k3) * np.exp(-alpha * dt_den) + (k3 - beta) * np.exp(-beta * dt_den))
            / (alpha - beta)
        )
        tau_elbow = min(0.65, max(0.10, math.log(alpha / beta) / ((alpha - beta) * span)))
        box_end = min(1.0, max(0.32, 2.3 * tau_elbow))
        boxes = [(ShapeType.BIEXPONENTIAL, 0.0, box_end, tau_elbow)]
        if box_end < 0.72:
            boxes.append((ShapeType.EXPONENTIAL, box_end, 1.0, 0.5 * (box_end + 1.0)))
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "alpha": alpha, "beta": beta, "k3": k3},
            "variant": variant,
            "raw_boxes": boxes,
        }

    if shape_type is ShapeType.MICHAELIS_MENTEN:
        km = float(rng.uniform(0.08, 0.72))
        if rng.random() < 0.55:
            variant = "low-km-clearance" if km < 0.25 else "saturating-clearance"
            y0 = float(rng.uniform(1.1, 2.5))
            v_max = float(rng.uniform(1.1, 2.9)) * y0 / span
            y_obs = km * wrightomega(np.log(y0 / km) + (y0 - v_max * dt_obs) / km)
            y_den = km * wrightomega(np.log(y0 / km) + (y0 - v_max * dt_den) / km)
            params = {"y0": y0, "V": v_max, "K": km}
        else:
            variant = "saturating-uptake"
            y0 = float(rng.uniform(0.02, 0.20))
            u0 = float(rng.uniform(1.1, 2.5))
            v_max = float(rng.uniform(1.1, 2.9)) * u0 / span
            y_obs = y0 + (u0 - km * wrightomega(np.log(u0 / km) + (u0 - v_max * dt_obs) / km))
            y_den = y0 + (u0 - km * wrightomega(np.log(u0 / km) + (u0 - v_max * dt_den) / km))
            params = {"y0": y0, "u0": u0, "V": v_max, "K": km}
        t_start, t_end, tau_knee = _window_05_95(tau_dense, y_den)
        t_start = 0.0
        t_end = max(0.35, t_end)
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": params,
            "variant": variant,
            "raw_boxes": [(ShapeType.MICHAELIS_MENTEN, t_start, t_end, tau_knee)],
        }

    if shape_type is ShapeType.LOGISTIC:
        k_cap = float(rng.uniform(0.9, 2.2))
        ratio = float(rng.uniform(8.0, 75.0))
        t_inflect = float(rng.uniform(0.24, 0.72)) * span
        r = math.log(ratio) / t_inflect
        base_off = float(rng.uniform(0.0, 0.15)) if rng.random() < 0.4 else 0.0
        rise_obs = k_cap / (1.0 + ratio * np.exp(-r * dt_obs))
        rise_den = k_cap / (1.0 + ratio * np.exp(-r * dt_den))
        if rng.random() < 0.72:
            variant = "steep-sigmoid" if ratio >= 30.0 else "classic-sigmoid"
            y_obs = base_off + rise_obs
            y_den = base_off + rise_den
        else:
            variant = "inverted-sigmoid"
            y_obs = base_off + (k_cap - rise_obs)
            y_den = base_off + (k_cap - rise_den)
        t_start, t_end, tau_inf = _window_05_95(tau_dense, y_den)
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"K": k_cap, "r": r, "t_inflect": t_inflect, "offset": base_off},
            "variant": variant,
            "raw_boxes": [(ShapeType.LOGISTIC, t_start, t_end, tau_inf)],
        }

    if shape_type is ShapeType.GOMPERTZ:
        k_cap = float(rng.uniform(0.9, 2.2))
        y0_frac = float(rng.uniform(0.01, 0.12))
        t_inflect = float(rng.uniform(0.20, 0.65)) * span
        r = math.log(-math.log(y0_frac)) / t_inflect
        g_obs = k_cap * np.power(y0_frac, np.exp(-r * dt_obs))
        g_den = k_cap * np.power(y0_frac, np.exp(-r * dt_den))
        if rng.random() < 0.75:
            variant = "asymmetric-growth"
            y_obs, y_den = g_obs, g_den
        else:
            variant = "inverted-asymmetric"
            y_obs = 0.05 + (k_cap - g_obs)
            y_den = 0.05 + (k_cap - g_den)
        t_start, t_end, tau_inf = _window_05_95(tau_dense, y_den)
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"K": k_cap, "y0_frac": y0_frac, "r": r, "t_inflect": t_inflect},
            "variant": variant,
            "raw_boxes": [(ShapeType.GOMPERTZ, t_start, t_end, tau_inf)],
        }

    if shape_type is ShapeType.HILL:
        n_coeff = float(rng.uniform(2.5, 5.8))
        y_hi = float(rng.uniform(0.9, 1.9))
        k_half = y_hi * float(rng.uniform(0.25, 0.42))
        decay = float(rng.uniform(5.2, 9.5)) / span
        v_max = decay * y_hi
        alphas = np.linspace(0.0, 1.0, 200)
        hill_gain = v_max / (decay * k_half)
        deficit = float(
            np.max(alphas - hill_gain * (alphas**n_coeff) / (1.0 + alphas**n_coeff))
        )
        margin = float(rng.uniform(0.06, 0.16))
        kb = decay * k_half * max(deficit + margin, 0.05)
        y0 = float(rng.uniform(0.01, 0.15)) * k_half
        y_obs, y_den = _solve_hill_all(
            t_obs,
            t_dense,
            y0=y0,
            kb=kb,
            v_max=v_max,
            k_half=k_half,
            n_coeff=n_coeff,
            decay=decay,
        )
        t_start, t_end, tau_inf = _window_05_95(tau_dense, y_den)
        variant = "ultrasensitive-switch" if n_coeff >= 4.2 else "cooperative-switch"
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "kb": kb, "V": v_max, "K": k_half, "n": n_coeff, "d": decay},
            "variant": variant,
            "raw_boxes": [(ShapeType.HILL, t_start, t_end, tau_inf)],
        }

    if shape_type is ShapeType.SQRT:
        y0 = float(rng.uniform(0.0, 0.25))
        eps = float(rng.uniform(0.008, 0.14))
        k = float(rng.uniform(0.8, 6.0)) / span
        y_obs = np.sqrt((y0 + eps) ** 2 + 2.0 * k * dt_obs) - eps
        y_den = np.sqrt((y0 + eps) ** 2 + 2.0 * k * dt_den) - eps
        mid_val = 0.5 * (float(y_den[0]) + float(y_den[-1]))
        tau_half = float(tau_dense[int(np.argmin(np.abs(y_den - mid_val)))])
        variant = "sharp-onset-sqrt" if eps < 0.04 else "diffusive-sqrt"
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "k_eps": eps, "k": k},
            "variant": variant,
            "raw_boxes": [(ShapeType.SQRT, 0.0, 1.0, tau_half)],
        }

    if shape_type is ShapeType.LOG:
        y0 = float(rng.uniform(0.0, 0.22))
        alpha = float(rng.uniform(2.5, 11.0))
        k0 = float(rng.uniform(1.2, 14.0)) / span
        y_obs = y0 + np.log1p(alpha * k0 * np.exp(-alpha * y0) * dt_obs) / alpha
        y_den = y0 + np.log1p(alpha * k0 * np.exp(-alpha * y0) * dt_den) / alpha
        mid_val = 0.5 * (float(y_den[0]) + float(y_den[-1]))
        tau_half = float(tau_dense[int(np.argmin(np.abs(y_den - mid_val)))])
        variant = "steep-elovich" if alpha >= 7.0 else "logarithmic-elovich"
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "alpha": alpha, "k0": k0},
            "variant": variant,
            "raw_boxes": [(ShapeType.LOG, 0.0, 1.0, tau_half)],
        }

    if shape_type is ShapeType.PULSE:
        mode = float(rng.random())
        u0 = float(rng.uniform(1.1, 2.8))
        y0 = float(rng.uniform(0.02, 0.20))
        if mode < 0.45:
            variant = "sharp-pk-pulse"
            k1 = float(rng.uniform(9.0, 22.0)) / span
            k2 = float(rng.uniform(0.55, 2.0)) / span
        elif mode < 0.85:
            variant = "broad-cascade-pulse"
            k1 = float(rng.uniform(2.5, 8.5)) / span
            k2 = float(rng.uniform(0.8, 3.8)) / span
            if abs(k1 - k2) < 0.25 / span:
                k2 = 0.45 * k1
        else:
            variant = "critical-alpha-pulse"
            k1 = float(rng.uniform(4.0, 10.0)) / span
            k2 = k1

        y_obs = _bateman_eval(dt_obs, y0, u0, k1, k2)
        y_den = _bateman_eval(dt_den, y0, u0, k1, k2)
        idx_pk = int(np.argmax(y_den))
        tau_peak = float(tau_dense[idx_pk])
        # Absorption turnaround finishes around 3 / k1 (or well clear of peak apex)
        k_fast = max(k1, k2)
        tau_end = min(1.0, max(tau_peak + 0.10, 3.0 / (k_fast * span)))
        if k1 * span <= 4.5:
            tau_end = max(tau_end, 0.55)
        boxes = [(ShapeType.PULSE, 0.0, tau_end, tau_peak)]
        if tau_end < 0.72:
            boxes.append((ShapeType.EXPONENTIAL, tau_end, 1.0, 0.5 * (tau_end + 1.0)))
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "u0": u0, "k1": k1, "k2": k2},
            "variant": variant,
            "raw_boxes": boxes,
        }

    # ShapeType.DAMPED_WAVE
    if rng.random() < 0.60:
        variant = "damped-harmonic"
        y_ss = float(rng.uniform(0.9, 1.8))
        amp = y_ss * float(rng.uniform(0.35, 0.72))
        cycles = float(rng.uniform(1.8, 4.2))
        omega = 2.0 * np.pi * cycles / span
        zeta = float(rng.uniform(1.2, 3.2)) / span
        phi = float(rng.uniform(-0.4 * np.pi, 0.4 * np.pi))
        y_obs = np.maximum(y_ss + amp * np.exp(-zeta * dt_obs) * np.cos(omega * dt_obs + phi), 1e-4)
        y_den = np.maximum(y_ss + amp * np.exp(-zeta * dt_den) * np.cos(omega * dt_den + phi), 1e-4)
        tau_act = min(1.0, max(0.45, 2.3 / (zeta * span)))
        tau_land = min(tau_act, 0.5 / cycles)
        params = {"y_ss": y_ss, "amp": amp, "omega": omega, "zeta": zeta, "phi": phi}
    else:
        variant = "lotka-feedback-wave"
        y_star = float(rng.uniform(0.45, 0.75))
        k_cap = y_star * float(rng.uniform(2.5, 5.8))
        omega = 2.0 * np.pi * float(rng.uniform(1.8, 3.6)) / span
        r = omega * float(rng.uniform(0.75, 1.35))
        d = (omega * omega) / (r * (1.0 - y_star / k_cap))
        a = d / y_star
        x_star = (r / a) * (1.0 - y_star / k_cap)
        y0 = y_star * float(rng.uniform(1.3, 1.95))
        x0 = x_star * float(rng.uniform(0.38, 0.72))
        y_obs, y_den = _solve_damped_lv_all(
            t_obs, t_dense, y0=y0, x0=x0, r=r, k_cap=k_cap, a=a, d=d
        )
        tau_act = 1.0
        tau_land = float(tau_dense[int(np.argmin(y_den[: max(4, y_den.size // 2)]))])
        params = {"y0": y0, "x0": x0, "r": r, "K": k_cap, "a": a, "d": d}

    return {
        "y_obs": y_obs,
        "y_dense": y_den,
        "params": params,
        "variant": variant,
        "raw_boxes": [(ShapeType.DAMPED_WAVE, 0.0, tau_act, tau_land)],
    }


def sample_pure_noise_recipe(
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
) -> dict[str, Any]:
    """Generate a non-ODE flat baseline + i.i.d. noise (true underlying curve is constant)."""
    level = float(rng.uniform(0.6, 1.6))
    y_obs = np.full_like(t_obs, level)
    y_den = np.full_like(t_dense, level)
    return {
        "y_obs": y_obs,
        "y_dense": y_den,
        "params": {"baseline": level},
        "variant": "flat-baseline",
        "raw_boxes": [(ShapeType.INVALID, 0.0, 1.0, 0.5)],
    }


def sample_step_jump_recipe(
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
) -> dict[str, Any]:
    """Generate a C^-1 discrete step discontinuity (dilution or bolus addition artifact)."""
    t0 = float(t_obs[0])
    span = max(float(t_obs[-1] - t0), 1e-6)
    tau_step = float(rng.uniform(0.28, 0.68))
    lo = float(rng.uniform(0.15, 0.45))
    hi = float(rng.uniform(1.1, 2.0))
    step_up = bool(rng.random() < 0.5)
    t_cut = t0 + tau_step * span
    y_obs = np.where(t_obs < t_cut, lo if step_up else hi, hi if step_up else lo)
    y_den = np.where(t_dense < t_cut, lo if step_up else hi, hi if step_up else lo)
    return {
        "y_obs": y_obs,
        "y_dense": y_den,
        "params": {"lo": lo, "hi": hi, "tau_step": tau_step},
        "variant": "step-jump-up" if step_up else "step-jump-down",
        "raw_boxes": [(ShapeType.INVALID, 0.0, 1.0, tau_step)],
    }


def sample_slope_kink_recipe(
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
) -> dict[str, Any]:
    """Generate a C^0 piecewise linear tent/hinge kink (non-smooth rate switch)."""
    t0 = float(t_obs[0])
    span = max(float(t_obs[-1] - t0), 1e-6)
    tau_kink = float(rng.uniform(0.28, 0.70))
    tau_obs = (t_obs - t0) / span
    tau_den = (t_dense - t0) / span

    y_start = float(rng.uniform(0.10, 0.35))
    y_mid = float(rng.uniform(1.1, 2.0))
    y_end = float(rng.uniform(0.15, 0.50))

    y_obs = np.where(
        tau_obs <= tau_kink,
        y_start + (y_mid - y_start) * (tau_obs / tau_kink),
        y_mid + (y_end - y_mid) * ((tau_obs - tau_kink) / (1.0 - tau_kink)),
    )
    y_den = np.where(
        tau_den <= tau_kink,
        y_start + (y_mid - y_start) * (tau_den / tau_kink),
        y_mid + (y_end - y_mid) * ((tau_den - tau_kink) / (1.0 - tau_kink)),
    )
    return {
        "y_obs": y_obs,
        "y_dense": y_den,
        "params": {"tau_kink": tau_kink, "y_mid": y_mid},
        "variant": "piecewise-tent-kink",
        "raw_boxes": [(ShapeType.INVALID, 0.0, 1.0, tau_kink)],
    }


def _build_box_on_curve(
    shape_type: ShapeType,
    t_start: float,
    t_end: float,
    landmark_time: float | None,
    curve: Curve,
    *,
    valid: bool = True,
    invalid_reason: InvalidReason | None = None,
) -> FeatureBox:
    ts = float(np.clip(min(t_start, t_end), 0.0, 0.96))
    te = float(np.clip(max(t_start, t_end), ts + 0.04, 1.0))
    mask = (curve.time >= ts - 1e-9) & (curve.time <= te + 1e-9)
    if np.any(mask):
        uw = curve.height[mask]
        h_min = float(np.min(uw))
        h_max = float(np.max(uw))
    else:
        h0 = float(np.interp(ts, curve.time, curve.height))
        h1 = float(np.interp(te, curve.time, curve.height))
        h_min, h_max = min(h0, h1), max(h0, h1)

    arc_s = float(np.interp(ts, curve.time, curve.progress))
    arc_e = float(np.interp(te, curve.time, curve.progress))
    return FeatureBox(
        shape_type=shape_type,
        time_start=ts,
        time_end=te,
        height_min=h_min,
        height_max=h_max,
        arc_start=arc_s,
        arc_end=arc_e,
        landmark_time=landmark_time,
        valid=valid,
        invalid_reason=invalid_reason,
    )


def perturb_bad_box(
    rng: np.random.Generator,
    ideal_box: FeatureBox,
    curve: Curve,
    target_type: ShapeType,
) -> FeatureBox:
    """Create an intentionally wrong split/crop with 1D time IoU < 0.42 vs ideal_box."""
    candidates: list[tuple[float, float]] = []
    width = ideal_box.time_end - ideal_box.time_start

    # Candidate 1: complement tail/lead outside ideal_box
    if ideal_box.time_end <= 0.76:
        candidates.append((ideal_box.time_end, 1.0))
    if ideal_box.time_start >= 0.24:
        candidates.append((0.0, ideal_box.time_start))

    # Candidate 2: extreme narrow slice (1/4 width) missing full feature geometry
    mid = (
        ideal_box.landmark_time
        if ideal_box.landmark_time is not None
        else 0.5 * (ideal_box.time_start + ideal_box.time_end)
    )
    half_slice = max(0.04, 0.14 * width)
    candidates.append((max(0.0, mid - half_slice), min(1.0, mid + half_slice)))
    candidates.append((ideal_box.time_start, ideal_box.time_start + 0.30 * width))
    candidates.append((ideal_box.time_end - 0.30 * width, ideal_box.time_end))

    rng.shuffle(candidates)
    for t0, t1 in candidates:
        cand = _build_box_on_curve(
            target_type,
            t0,
            t1,
            None,
            curve,
            valid=False,
            invalid_reason=InvalidReason.BAD_BOX,
        )
        if cand.iou_1d(ideal_box) < 0.42:
            return cand

    # Guaranteed fallback disjoint end strip
    fallback = _build_box_on_curve(
        target_type,
        0.86 if ideal_box.time_end < 0.85 else 0.0,
        1.0 if ideal_box.time_end < 0.85 else 0.14,
        None,
        curve,
        valid=False,
        invalid_reason=InvalidReason.BAD_BOX,
    )
    return fallback
