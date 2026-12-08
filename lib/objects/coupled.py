"""Coupled 2-state Objects: Pulse (source-to-sink cascade)."""

from typing import TYPE_CHECKING

import numpy as np

from lib.antimony import format_antimony_model, sanitize_symbol
from lib.objects.base import (
    Object,
    ObjectBuild,
    ODEModel,
    resolve_input_symbol,
)
from lib.types import FloatArray, TraceData

if TYPE_CHECKING:
    from lib.curve.builder import Curve


def _bateman_eval(dt: FloatArray, y0: float, u0: float, k1: float, k2: float) -> FloatArray:
    e2 = np.exp(-k2 * dt)
    if abs(k1 - k2) < 1e-5 * (k1 + k2 + 1e-12):
        return y0 * e2 + u0 * k1 * dt * np.exp(-k1 * dt)
    e1 = np.exp(-k1 * dt)
    return y0 * e2 + u0 * (k1 / (k2 - k1)) * (e1 - e2)


class Pulse(Object):
    """Two-step source-to-sink turnaround cascade (U -> Y; k1 * U; Y -> ; k2 * Y)."""

    name = "Pulse"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        k1 = float(rng.uniform(2.5, 11.0)) / span
        k2 = float(rng.uniform(0.5, 3.5)) / span
        if abs(k1 - k2) < 0.2 / span:
            k2 = k1 * 0.45
        u0 = float(rng.uniform(1.0, 2.5))
        y0 = float(rng.uniform(0.0, 0.15))
        return _bateman_eval(dt, y0, u0, k1, k2)

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        u_sym, u0_given = resolve_input_symbol(trace)
        if curve is not None:
            y_str = trace.scale.to_y(curve.height)
            y0_init = float(np.clip(y_str[0], 1e-4 * y_scale, y_scale))
            peak_idx = int(np.argmax(curve.height))
            t_peak = max(float(curve.time[peak_idx]) * t_span, 0.08 * t_span)
            k1_init = float(np.clip(2.0 / t_peak, 0.5 / t_span, 25.0 / t_span))
            tail_mask = curve.time > float(curve.time[peak_idx]) + 0.10
            if np.any(tail_mask):
                tail_k = float(np.median(-curve.log_rate[tail_mask])) / t_span
                k2_init = float(np.clip(tail_k, 0.2 / t_span, 15.0 / t_span))
            else:
                k2_init = float(np.clip(0.5 / t_peak, 0.2 / t_span, 15.0 / t_span))
        else:
            y_mean = trace.scale.to_y(trace.u_mean)
            y0_init = float(np.clip(y_mean[0], 1e-4 * y_scale, y_scale))
            peak_idx = int(np.argmax(y_mean))
            t_peak = max(float(trace.t[peak_idx] - t0), 0.1 * t_span)
            k1_init = float(np.clip(2.0 / t_peak, 0.5 / t_span, 25.0 / t_span))
            k2_init = float(np.clip(0.5 / t_peak, 0.2 / t_span, 15.0 / t_span))

        lock_u0 = u_sym != "_X1" and u0_given is not None and u0_given >= 0.7 * y_scale
        if lock_u0:
            assert u0_given is not None
            u0_fixed = float(u0_given)

            def rhs_locked(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
                u_val, y_val = max(float(s[0]), 0.0), max(float(s[1]), 0.0)
                return np.array([-th[1] * u_val, th[1] * u_val - th[2] * y_val], dtype=np.float64)

            ode = ODEModel(
                state_names=(u_sym, y_sym),
                param_names=("y0", "k1", "k2"),
                t0=t0,
                rhs=rhs_locked,
                initial_state=lambda th: np.array([u0_fixed, th[0]], dtype=np.float64),
                output_index=1,
                fast_eval=lambda t_q, th: _bateman_eval(t_q - t0, th[0], u0_fixed, th[1], th[2]),
            )

            def to_antimony_locked(th: FloatArray) -> str:
                return format_antimony_model(
                    "pulse_cascade",
                    [(u_sym, u0_fixed), (y_sym, float(th[0]))],
                    [f"{u_sym} -> {y_sym}; k1 * {u_sym}", f"{y_sym} -> ; k2 * {y_sym}"],
                    [("k1", float(th[1])), ("k2", float(th[2]))],
                )

            return ObjectBuild(
                ode=ode,
                theta0=np.array([y0_init, k1_init, k2_init], dtype=np.float64),
                lower=np.array([1e-5 * y_scale, 0.05 / t_span, 0.02 / t_span]),
                upper=np.array([2.0 * y_scale, 50.0 / t_span, 40.0 / t_span]),
                to_antimony=to_antimony_locked,
            )

        u0_init = float(u0_given) if u0_given is not None else 1.6 * y_scale

        def rhs_free(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            u_val, y_val = max(float(s[0]), 0.0), max(float(s[1]), 0.0)
            return np.array([-th[2] * u_val, th[2] * u_val - th[3] * y_val], dtype=np.float64)

        ode = ODEModel(
            state_names=(u_sym, y_sym),
            param_names=("y0", "u0", "k1", "k2"),
            t0=t0,
            rhs=rhs_free,
            initial_state=lambda th: np.array([th[1], th[0]], dtype=np.float64),
            output_index=1,
            fast_eval=lambda t_q, th: _bateman_eval(t_q - t0, th[0], th[1], th[2], th[3]),
        )

        def to_antimony_free(th: FloatArray) -> str:
            return format_antimony_model(
                "pulse_cascade",
                [(u_sym, float(th[1])), (y_sym, float(th[0]))],
                [f"{u_sym} -> {y_sym}; k1 * {u_sym}", f"{y_sym} -> ; k2 * {y_sym}"],
                [("k1", float(th[2])), ("k2", float(th[3]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, u0_init, k1_init, k2_init], dtype=np.float64),
            lower=np.array([1e-5 * y_scale, 0.1 * y_scale, 0.05 / t_span, 0.02 / t_span]),
            upper=np.array([2.0 * y_scale, 20.0 * y_scale, 50.0 / t_span, 40.0 / t_span]),
            to_antimony=to_antimony_free,
        )


__all__ = ["Pulse"]
