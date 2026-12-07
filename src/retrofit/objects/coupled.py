"""Coupled 2-state Objects: Pulse (source-to-sink cascade) and DampedWave (feedback)."""

from typing import TYPE_CHECKING

import numpy as np

from retrofit.antimony import format_antimony_model, sanitize_symbol
from retrofit.objects.base import (
    Object,
    ObjectBuild,
    ODEModel,
    integrate_ode,
    resolve_input_symbol,
)
from retrofit.types import FloatArray, TraceData

if TYPE_CHECKING:
    from retrofit.curve.builder import Curve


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
        del curve
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        u_sym, u0_given = resolve_input_symbol(trace)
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


class DampedWave(Object):
    """Damped oscillatory negative-feedback loop via latent state _X1."""

    name = "DampedWave"

    @staticmethod
    def _rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
        y_val = max(float(s[0]), 0.0)
        x_val = max(float(s[1]), 0.0)
        dy = th[2] * y_val * (1.0 - y_val / th[3]) - th[4] * y_val * x_val
        dx = th[4] * y_val * x_val - th[5] * x_val
        return np.array([dy, dx], dtype=np.float64)

    @staticmethod
    def _jac(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
        y_val = max(float(s[0]), 0.0)
        x_val = max(float(s[1]), 0.0)
        r, k_cap, a, d = float(th[2]), float(th[3]), float(th[4]), float(th[5])
        return np.array(
            [
                [r * (1.0 - 2.0 * y_val / k_cap) - a * x_val, -a * y_val],
                [a * x_val, a * y_val - d],
            ],
            dtype=np.float64,
        )

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        span = max(float(t[-1] - t[0]), 1e-6)
        y_star = float(rng.uniform(0.4, 0.7))
        k_cap = y_star * float(rng.uniform(2.5, 6.0))
        omega = 2.0 * np.pi * float(rng.uniform(1.8, 4.0)) / span
        r = omega * float(rng.uniform(0.7, 1.4))
        d = (omega * omega) / (r * (1.0 - y_star / k_cap))
        a = d / y_star
        x_star = (r / a) * (1.0 - y_star / k_cap)
        y0 = y_star * float(rng.uniform(1.3, 2.0))
        x0 = x_star * float(rng.uniform(0.35, 0.75))

        ode = ODEModel(
            state_names=("Y", "_X1"),
            param_names=("y0", "x0", "r", "K", "a", "d"),
            t0=float(t[0]),
            rhs=self._rhs,
            initial_state=lambda th: np.array([th[0], th[1]], dtype=np.float64),
            jac=self._jac,
        )
        return integrate_ode(ode, t, np.array([y0, x0, r, k_cap, a, d], dtype=np.float64))

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_mean = trace.scale.to_y(trace.u_mean)

        if curve is not None and float(curve.spectrum.get("power", 0.0)) > 0.35:
            cycles = max(1.5, float(curve.spectrum["cycles"]))
        else:
            centered = trace.u_mean - float(np.mean(trace.u_mean))
            crossings = int(np.sum(np.diff(np.signbit(centered))))
            cycles = max(1.5, 0.5 * crossings)

        omega = 2.0 * np.pi * cycles / t_span
        y_avg = max(float(np.mean(y_mean)), 0.1 * y_scale)
        y0_init = float(np.clip(y_mean[0], 0.05 * y_scale, 2.0 * y_scale))
        r_init = omega
        d_init = omega
        k_init = 3.5 * y_avg
        a_init = d_init / y_avg
        x0_init = max((r_init / a_init) * (1.0 - y_avg / k_init) * 0.6, 1e-3)

        ode = ODEModel(
            state_names=(y_sym, "_X1"),
            param_names=("y0", "x0", "r", "K", "a", "d"),
            t0=t0,
            rhs=self._rhs,
            initial_state=lambda th: np.array([th[0], th[1]], dtype=np.float64),
            jac=self._jac,
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "damped_feedback_oscillator",
                [(y_sym, float(th[0])), ("_X1", float(th[1]))],
                [
                    f"-> {y_sym}; r * {y_sym} * (1 - {y_sym} / K)",
                    f"{y_sym} + _X1 -> 2 _X1; a * {y_sym} * _X1",
                    "_X1 -> ; d * _X1",
                ],
                [
                    ("r", float(th[2])),
                    ("K", float(th[3])),
                    ("a", float(th[4])),
                    ("d", float(th[5])),
                ],
            )

        theta0 = np.array([y0_init, x0_init, r_init, k_init, a_init, d_init], dtype=np.float64)
        lower = np.array(
            [
                1e-3 * y_scale,
                1e-4,
                0.5 / t_span,
                0.5 * y_scale,
                0.1 / (t_span * y_scale),
                0.5 / t_span,
            ]
        )
        upper = np.array(
            [
                3.0 * y_scale,
                10.0 * max(x0_init, 1.0),
                32.0 / t_span,
                10.0 * y_scale,
                40.0 / (t_span * y_scale),
                32.0 / t_span,
            ]
        )
        return ObjectBuild(
            ode=ode, theta0=theta0, lower=lower, upper=upper, to_antimony=to_antimony
        )


__all__ = ["DampedWave", "Pulse"]
