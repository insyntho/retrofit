"""Pure analytic recipes, ideal feature boxes, and hard negatives for ``Rune(y, x, m, osc)``."""

import math
from typing import Any

import numpy as np

from lib.curve.builder import Curve
from lib.types import FloatArray
from src.gen.types import (
    FeatureBox,
    InvalidReason,
    Rune,
    XAxis,
    YAxis,
    resolve_rune,
)


def _bateman_eval(dt: FloatArray, y0: float, u0: float, k1: float, k2: float) -> FloatArray:
    """Two-exponential difference (opposite-sign ``log:plain:m2``), including k1 == k2."""
    e2 = np.exp(-k2 * dt)
    if abs(k1 - k2) < 1e-5 * (k1 + k2 + 1e-12):
        return y0 * e2 + u0 * k1 * dt * np.exp(-k1 * dt)
    e1 = np.exp(-k1 * dt)
    return y0 * e2 + u0 * (k1 / (k2 - k1)) * (e1 - e2)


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

    if t1 - t0 < 0.22:
        mid = 0.5 * (t0 + t1)
        t0 = max(0.0, mid - 0.14)
        t1 = min(1.0, mid + 0.14)

    dy = np.abs(np.gradient(y_dense, tau_dense, edge_order=2))
    tau_inf = float(tau_dense[int(np.argmax(dy))])
    return t0, t1, tau_inf


def sample_truth_recipe(
    rune_spec: Rune | str,
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
    *,
    variant: str | None = None,
) -> dict[str, Any]:
    """Sample pure analytic parameters, clean curves, and ideal boxes for ``Rune(y, x, m, osc)``."""
    rune = resolve_rune(rune_spec)
    t0 = float(t_obs[0])
    span = max(float(t_obs[-1] - t0), 1e-6)
    dt_obs = t_obs - t0
    dt_den = t_dense - t0
    tau_dense = dt_den / span
    y_ax, x_ax, m, osc = rune.y, rune.x, rune.m, rune.osc

    if not osc and m == 1:
        if y_ax is YAxis.PLAIN and x_ax is XAxis.PLAIN:
            roll = float(rng.random())
            if variant == "line":
                # Pure line on [0, 1] for the full-curve benchmark: keep the rising/falling
                # split but never emit the delayed-ramp kink, which is only a plain rune
                # inside its own sub-window (measured by the box-based ride accuracy eval).
                variant = "rising" if roll < 0.42 / 0.80 else "falling"
            if variant == "rising" or (variant is None and roll < 0.42):
                vname = "rising"
                y0 = float(rng.uniform(0.05, 0.45))
                k0 = float(rng.uniform(0.6, 3.0)) / span
                y_obs = y0 + k0 * dt_obs
                y_den = y0 + k0 * dt_den
                params = {"y0": y0, "k0": k0}
                raw_boxes = [(rune, 0.0, 1.0, 0.5)]
            elif variant == "falling" or (variant is None and roll < 0.80):
                vname = "falling"
                y0 = float(rng.uniform(1.2, 4.0))
                k0 = float(rng.uniform(0.35, 0.85)) * y0 / span
                y_obs = np.maximum(y0 - k0 * dt_obs, 0.0)
                y_den = np.maximum(y0 - k0 * dt_den, 0.0)
                params = {"y0": y0, "k0": -k0}
                raw_boxes = [(rune, 0.0, 1.0, 0.5)]
            else:
                vname = "delayed-ramp"
                y0 = float(rng.uniform(0.08, 0.30))
                tau_on = float(rng.uniform(0.18, 0.42))
                k0 = float(rng.uniform(1.2, 3.2)) / (span * (1.0 - tau_on))
                y_obs = y0 + k0 * np.maximum(dt_obs - tau_on * span, 0.0)
                y_den = y0 + k0 * np.maximum(dt_den - tau_on * span, 0.0)
                params = {"y0": y0, "k0": k0, "tau_onset": tau_on}
                raw_boxes = [(rune, tau_on, 1.0, 0.5 * (tau_on + 1.0))]
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": params,
                "variant": vname,
                "raw_boxes": raw_boxes,
            }

        if y_ax is YAxis.PLAIN and x_ax is XAxis.LOG:
            y0 = float(rng.uniform(0.0, 0.22))
            alpha = float(rng.uniform(2.5, 11.0))
            k0 = float(rng.uniform(1.2, 14.0)) / span
            b = alpha * k0 * math.exp(-alpha * y0)
            y_obs = y0 + np.log1p(b * dt_obs) / alpha
            y_den = y0 + np.log1p(b * dt_den) / alpha
            mid_val = 0.5 * (float(y_den[0]) + float(y_den[-1]))
            tau_half = float(tau_dense[int(np.argmin(np.abs(y_den - mid_val)))])
            vname = "steep-log" if alpha >= 7.0 else "logarithmic"
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": {"y0": y0, "alpha": alpha, "b": b * span},
                "variant": vname,
                "raw_boxes": [(rune, 0.0, 1.0, tau_half)],
            }

        if y_ax is YAxis.LOG and x_ax is XAxis.PLAIN:
            k = float(rng.uniform(1.5, 7.5)) / span
            if rng.random() < 0.55:
                vname = "pure-decay"
                y0 = float(rng.uniform(1.0, 5.0))
                y_obs = y0 * np.exp(-k * dt_obs)
                y_den = y0 * np.exp(-k * dt_den)
                params = {"y0": y0, "k": k}
            else:
                vname = "approach-equilibrium"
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
                "variant": vname,
                "raw_boxes": [(rune, 0.0, tau_95, tau_half)],
            }

        if y_ax is YAxis.LOG and x_ax is XAxis.LOG:
            roll = float(rng.random())
            if roll < 0.50:
                p_exp = 0.5
                y0 = float(rng.uniform(0.0, 0.25))
                eps = float(rng.uniform(0.008, 0.14))
                k = float(rng.uniform(0.8, 6.0)) / span
                y_obs = np.sqrt((y0 + eps) ** 2 + 2.0 * k * dt_obs) - eps
                y_den = np.sqrt((y0 + eps) ** 2 + 2.0 * k * dt_den) - eps
                b_norm = 2.0 * k * span / ((y0 + eps) ** 2)
                vname = "sharp-sqrt" if eps < 0.04 else "diffusive-sqrt"
            elif roll < 0.80:
                p_exp = float(rng.uniform(0.22, 0.72))
                b_norm = float(10.0 ** rng.uniform(0.8, 2.8))
                y0 = float(rng.uniform(0.02, 0.25))
                amp = float(rng.uniform(1.0, 2.8))
                g_end = math.expm1(p_exp * math.log1p(b_norm)) / (b_norm * p_exp)
                scale = amp / max(g_end, 1e-9)
                y_obs = y0 + scale * np.expm1(p_exp * np.log1p(b_norm * dt_obs / span)) / (
                    b_norm * p_exp
                )
                y_den = y0 + scale * np.expm1(p_exp * np.log1p(b_norm * dt_den / span)) / (
                    b_norm * p_exp
                )
                vname = "sublinear-power"
            else:
                p_exp = float(rng.uniform(-1.2, -0.45))
                b_norm = float(rng.uniform(2.0, 14.0))
                y0 = float(rng.uniform(1.0, 3.5))
                y_obs = y0 * np.power(1.0 + b_norm * (dt_obs / span), p_exp)
                y_den = y0 * np.power(1.0 + b_norm * (dt_den / span), p_exp)
                vname = "power-decay"

            mid_val = 0.5 * (float(y_den[0]) + float(y_den[-1]))
            tau_half = float(tau_dense[int(np.argmin(np.abs(y_den - mid_val)))])
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": {"y0": y0, "b": b_norm, "power": p_exp},
                "variant": vname,
                "raw_boxes": [(rune, 0.0, 1.0, tau_half)],
            }

        if y_ax is YAxis.LOGIT and x_ax is XAxis.PLAIN:
            k_cap = float(rng.uniform(0.9, 2.2))
            ratio = float(rng.uniform(8.0, 75.0))
            t_inflect = float(rng.uniform(0.24, 0.72)) * span
            r = math.log(ratio) / t_inflect
            base_off = float(rng.uniform(0.0, 0.15)) if rng.random() < 0.4 else 0.0
            rise_obs = k_cap / (1.0 + ratio * np.exp(-r * dt_obs))
            rise_den = k_cap / (1.0 + ratio * np.exp(-r * dt_den))
            if rng.random() < 0.72:
                vname = "steep-sigmoid" if ratio >= 30.0 else "classic-sigmoid"
                y_obs = base_off + rise_obs
                y_den = base_off + rise_den
            else:
                vname = "inverted-sigmoid"
                y_obs = base_off + (k_cap - rise_obs)
                y_den = base_off + (k_cap - rise_den)
            t_start, t_end, tau_inf = _window_05_95(tau_dense, y_den)
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": {"K": k_cap, "r": r, "t_inflect": t_inflect, "offset": base_off},
                "variant": vname,
                "raw_boxes": [(rune, t_start, t_end, tau_inf)],
            }

        if y_ax is YAxis.LOGIT and x_ax is XAxis.LOG:
            n_coeff = float(rng.uniform(2.2, 7.5))
            tau_mid = float(rng.uniform(0.18, 0.52))
            tau_shift = float(rng.uniform(0.0, 0.06)) if rng.random() < 0.4 else 0.0
            amp = float(rng.uniform(0.9, 2.2))
            base_off = float(rng.uniform(0.02, 0.18)) if rng.random() < 0.45 else 0.0
            x_obs = dt_obs / span
            x_den = dt_den / span
            z_obs = np.clip(
                n_coeff * np.log(np.maximum(x_obs + tau_shift, 1e-12) / (tau_mid + tau_shift)),
                -60.0,
                60.0,
            )
            z_den = np.clip(
                n_coeff * np.log(np.maximum(x_den + tau_shift, 1e-12) / (tau_mid + tau_shift)),
                -60.0,
                60.0,
            )
            sig_obs = 1.0 / (1.0 + np.exp(-z_obs))
            sig_den = 1.0 / (1.0 + np.exp(-z_den))
            if rng.random() < 0.75:
                vname = "steep-log-logistic" if n_coeff >= 4.5 else "skewed-log-logistic"
                y_obs = base_off + amp * sig_obs
                y_den = base_off + amp * sig_den
            else:
                vname = "inverted-log-logistic"
                y_obs = base_off + amp * (1.0 - sig_obs)
                y_den = base_off + amp * (1.0 - sig_den)
            t_start, t_end, tau_inf = _window_05_95(tau_dense, y_den)
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": {
                    "amp": amp,
                    "n": n_coeff,
                    "tau_mid": tau_mid,
                    "tau_shift": tau_shift,
                    "offset": base_off,
                },
                "variant": vname,
                "raw_boxes": [(rune, t_start, t_end, tau_inf)],
            }

    if not osc and m == 2 and y_ax is YAxis.LOG and x_ax is XAxis.PLAIN:
        tail_rune = Rune(YAxis.LOG, XAxis.PLAIN, 1, False)
        draw_biexp = variant == "biexp" or (variant is None and rng.random() < 0.40)
        if draw_biexp:
            y0 = float(rng.uniform(1.2, 5.0))
            beta = float(rng.uniform(0.35, 1.7)) / span
            ratio_ab = float(rng.uniform(5.0, 18.0))
            alpha = beta * ratio_ab
            k3 = float(rng.uniform(beta + 0.15 * (alpha - beta), alpha - 0.15 * (alpha - beta)))
            vname = "biexp-sharp-elbow" if ratio_ab >= 10.0 else "biexp-two-phase"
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
            boxes: list[tuple[Rune, float, float, float]] = [(rune, 0.0, box_end, tau_elbow)]
            if box_end < 0.72:
                boxes.append((tail_rune, box_end, 1.0, 0.5 * (box_end + 1.0)))
            return {
                "y_obs": y_obs,
                "y_dense": y_den,
                "params": {"y0": y0, "alpha": alpha, "beta": beta, "k3": k3},
                "variant": vname,
                "raw_boxes": boxes,
            }

        mode = float(rng.random())
        u0 = float(rng.uniform(1.1, 2.8))
        y0 = float(rng.uniform(0.02, 0.20))
        if mode < 0.45:
            vname = "pulse-sharp-pk"
            k1 = float(rng.uniform(9.0, 22.0)) / span
            k2 = float(rng.uniform(0.55, 2.0)) / span
        elif mode < 0.85:
            vname = "pulse-broad-cascade"
            k1 = float(rng.uniform(2.5, 8.5)) / span
            k2 = float(rng.uniform(0.8, 3.8)) / span
            if abs(k1 - k2) < 0.25 / span:
                k2 = 0.45 * k1
        else:
            vname = "pulse-critical-alpha"
            k1 = float(rng.uniform(4.0, 10.0)) / span
            k2 = k1

        y_obs = _bateman_eval(dt_obs, y0, u0, k1, k2)
        y_den = _bateman_eval(dt_den, y0, u0, k1, k2)
        idx_pk = int(np.argmax(y_den))
        tau_peak = float(tau_dense[idx_pk])
        k_fast = max(k1, k2)
        tau_end = min(1.0, max(tau_peak + 0.10, 3.0 / (k_fast * span)))
        if k1 * span <= 4.5:
            tau_end = max(tau_end, 0.55)
        boxes = [(rune, 0.0, tau_end, tau_peak)]
        if tau_end < 0.72:
            boxes.append((tail_rune, tau_end, 1.0, 0.5 * (tau_end + 1.0)))
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y0": y0, "u0": u0, "k1": k1, "k2": k2},
            "variant": vname,
            "raw_boxes": boxes,
        }

    if osc and m == 1 and x_ax is XAxis.PLAIN and y_ax in (YAxis.PLAIN, YAxis.LOG):
        max_cyc = min(3.4, max(1.35, (t_obs.size - 1) / 4.5))
        min_cyc = min(1.25, max_cyc - 0.1)
        cycles = float(rng.uniform(min_cyc, max_cyc))
        omega = 2.0 * math.pi * cycles / span
        if y_ax is YAxis.PLAIN:
            vname = "sustained-wave"
            zeta = 0.0
        else:
            vname = "damped-wave"
            zeta = float(rng.uniform(1.0, 3.2)) / span
        y_ss = float(rng.uniform(0.9, 1.8))
        amp = y_ss * float(rng.uniform(0.42, 0.72))
        phi = float(rng.uniform(-math.pi, math.pi))
        y_obs = np.maximum(y_ss + amp * np.exp(-zeta * dt_obs) * np.cos(omega * dt_obs + phi), 1e-4)
        y_den = np.maximum(y_ss + amp * np.exp(-zeta * dt_den) * np.cos(omega * dt_den + phi), 1e-4)
        tau_act = 1.0 if zeta == 0.0 else min(1.0, max(0.55, 2.5 / (zeta * span)))
        tau_land = min(tau_act, 0.5 / cycles)
        return {
            "y_obs": y_obs,
            "y_dense": y_den,
            "params": {"y_ss": y_ss, "amp": amp, "zeta": zeta, "omega": omega, "phi": phi},
            "variant": vname,
            "raw_boxes": [(rune, 0.0, tau_act, tau_land)],
        }

    raise ValueError(f"No truth recipe implemented for rune {rune!r}")


def sample_pure_noise_recipe(
    rng: np.random.Generator,
    t_obs: FloatArray,
    t_dense: FloatArray,
) -> dict[str, Any]:
    """Generate a flat baseline + i.i.d. noise (true underlying curve is constant)."""
    level = float(rng.uniform(0.6, 1.6))
    y_obs = np.full_like(t_obs, level)
    y_den = np.full_like(t_dense, level)
    return {
        "y_obs": y_obs,
        "y_dense": y_den,
        "params": {"baseline": level},
        "variant": "flat-baseline",
        "raw_boxes": [(None, 0.0, 1.0, 0.5)],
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
        "raw_boxes": [(None, 0.0, 1.0, tau_step)],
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
        "raw_boxes": [(None, 0.0, 1.0, tau_kink)],
    }


def _build_box_on_curve(
    rune: Rune | None,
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
        rune=rune,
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
    target_rune: Rune,
) -> FeatureBox:
    """Create an intentionally wrong split/crop with 1D time IoU < 0.42 vs ideal_box."""
    candidates: list[tuple[float, float]] = []
    width = ideal_box.time_end - ideal_box.time_start

    if ideal_box.time_end <= 0.76:
        candidates.append((ideal_box.time_end, 1.0))
    if ideal_box.time_start >= 0.24:
        candidates.append((0.0, ideal_box.time_start))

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
            target_rune,
            t0,
            t1,
            None,
            curve,
            valid=False,
            invalid_reason=InvalidReason.BAD_BOX,
        )
        if cand.iou_1d(ideal_box) < 0.42:
            return cand

    return _build_box_on_curve(
        target_rune,
        0.86 if ideal_box.time_end < 0.85 else 0.0,
        1.0 if ideal_box.time_end < 0.85 else 0.14,
        None,
        curve,
        valid=False,
        invalid_reason=InvalidReason.BAD_BOX,
    )
