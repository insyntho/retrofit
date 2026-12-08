"""Elementary pure-math dynamical Objects: Linear, Exponential, BiExponential, Sqrt, Log."""

from typing import TYPE_CHECKING

import numpy as np

from lib.antimony import format_antimony_model, sanitize_symbol
from lib.objects.base import Object, ObjectBuild, ODEModel
from lib.types import FloatArray, TraceData

if TYPE_CHECKING:
    from lib.curve.builder import Curve


class Linear(Object):
    """Zero-order constant rate law (-> Y; k0 or Y -> ; k0)."""

    name = "Linear"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        if rng.random() < 0.5:
            y0 = float(rng.uniform(0.05, 0.4))
            k0 = float(rng.uniform(0.5, 3.0)) / span
            return y0 + k0 * dt
        y0 = float(rng.uniform(1.0, 4.0))
        k0 = float(rng.uniform(0.3, 0.85)) * y0 / span
        return np.maximum(y0 - k0 * dt, 0.0)

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            dt_ref = curve.time * t_span
            y_ref = trace.scale.to_y(curve.height)
        else:
            dt_ref = trace.t - t0
            y_ref = trace.scale.to_y(trace.u_mean)

        slope, intercept = np.polyfit(dt_ref, y_ref, 1)
        rising = bool(slope >= 0.0)
        y0_init = float(np.clip(intercept, 1e-4 * y_scale, 2.0 * y_scale))
        k0_init = float(np.clip(abs(slope), 1e-4 * y_scale / t_span, 5.0 * y_scale / t_span))
        eps = 1e-4 * y_scale

        def rhs(_t: float, state: FloatArray, theta: FloatArray) -> FloatArray:
            if rising:
                return np.array([theta[1]], dtype=np.float64)
            y_pos = max(float(state[0]), 0.0)
            return np.array([-theta[1] * y_pos / (y_pos + eps)], dtype=np.float64)

        def fast_eval(t_q: FloatArray, theta: FloatArray) -> FloatArray:
            dq = t_q - t0
            if rising:
                return theta[0] + theta[1] * dq
            return np.maximum(theta[0] - theta[1] * dq, 0.0)

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "k0"),
            t0=t0,
            rhs=rhs,
            initial_state=lambda theta: np.array([theta[0]], dtype=np.float64),
            fast_eval=fast_eval,
        )

        def to_antimony(theta: FloatArray) -> str:
            rxn = (
                f"-> {y_sym}; k0"
                if rising
                else f"{y_sym} -> ; k0 * {y_sym} / ({y_sym} + {eps:.3g})"
            )
            return format_antimony_model(
                "linear_ode",
                [(y_sym, float(theta[0]))],
                [rxn],
                [("k0", float(theta[1]))],
            )

        theta0 = np.array([y0_init, k0_init], dtype=np.float64)
        lower = np.array([1e-5 * y_scale, 1e-6 * y_scale / t_span], dtype=np.float64)
        upper = np.array([3.0 * y_scale, 20.0 * y_scale / t_span], dtype=np.float64)
        return ObjectBuild(
            ode=ode, theta0=theta0, lower=lower, upper=upper, to_antimony=to_antimony
        )


class Exponential(Object):
    """First-order decay (Y -> ; k1 * Y) or approach to equilibrium."""

    name = "Exponential"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        k = float(rng.uniform(1.4, 7.0)) / span
        if rng.random() < 0.55:
            y0 = float(rng.uniform(1.0, 5.0))
            return y0 * np.exp(-k * dt)
        y0 = float(rng.uniform(0.0, 0.3))
        y_ss = y0 + float(rng.uniform(0.8, 3.0))
        return y0 * np.exp(-k * dt) + y_ss * (1.0 - np.exp(-k * dt))

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            y_ref = trace.scale.to_y(curve.height)
            rising = bool(curve.height[-1] > curve.height[0])
        else:
            y_ref = trace.scale.to_y(trace.u_mean)
            rising = bool(trace.u_mean[-1] > trace.u_mean[0])

        if not rising:
            y0_init = float(np.clip(y_ref[0], 1e-3 * y_scale, 2.0 * y_scale))
            if curve is not None:
                med_k = float(np.median(-curve.log_rate)) / t_span
                if np.isfinite(med_k) and med_k > 0.0:
                    k1_init = float(np.clip(med_k, 0.1 / t_span, 15.0 / t_span))
                else:
                    ratio = float(np.clip(y_ref[-1] / max(y0_init, 1e-9), 0.01, 0.95))
                    k1_init = float(np.clip(-np.log(ratio) / t_span, 0.1 / t_span, 15.0 / t_span))
            else:
                ratio = float(np.clip(y_ref[-1] / max(y0_init, 1e-9), 0.01, 0.95))
                k1_init = float(np.clip(-np.log(ratio) / t_span, 0.1 / t_span, 15.0 / t_span))

            ode = ODEModel(
                state_names=(y_sym,),
                param_names=("y0", "k1"),
                t0=t0,
                rhs=lambda _t, s, th: np.array([-th[1] * max(float(s[0]), 0.0)], dtype=np.float64),
                initial_state=lambda th: np.array([th[0]], dtype=np.float64),
                fast_eval=lambda t_q, th: th[0] * np.exp(-th[1] * (t_q - t0)),
            )

            def to_antimony_fall(th: FloatArray) -> str:
                return format_antimony_model(
                    "exponential_decay",
                    [(y_sym, float(th[0]))],
                    [f"{y_sym} -> ; k1 * {y_sym}"],
                    [("k1", float(th[1]))],
                )

            return ObjectBuild(
                ode=ode,
                theta0=np.array([y0_init, k1_init], dtype=np.float64),
                lower=np.array([1e-4 * y_scale, 1e-3 / t_span], dtype=np.float64),
                upper=np.array([3.0 * y_scale, 30.0 / t_span], dtype=np.float64),
                to_antimony=to_antimony_fall,
            )

        y0_init = float(np.clip(y_ref[0], 1e-4 * y_scale, y_scale))
        y_ss_init = max(float(y_ref[-1]), y0_init + 0.1 * y_scale)
        if curve is not None:
            s0_phys = max(float(curve.slope[0]) * y_scale / t_span, 1e-3 * y_scale / t_span)
            k_out_init = float(
                np.clip(s0_phys / max(y_ss_init - y0_init, 1e-6), 0.2 / t_span, 15.0 / t_span)
            )
        else:
            k_out_init = 3.0 / t_span
        k_in_init = max(y_ss_init * k_out_init, 1e-3 * y_scale / t_span)

        def fast_rise(t_q: FloatArray, th: FloatArray) -> FloatArray:
            dq = t_q - t0
            ss = th[1] / th[2]
            e_kt = np.exp(-th[2] * dq)
            return th[0] * e_kt + ss * (1.0 - e_kt)

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "k_in", "k_out"),
            t0=t0,
            rhs=lambda _t, s, th: np.array([th[1] - th[2] * float(s[0])], dtype=np.float64),
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            fast_eval=fast_rise,
        )

        def to_antimony_rise(th: FloatArray) -> str:
            return format_antimony_model(
                "exponential_approach",
                [(y_sym, float(th[0]))],
                [f"-> {y_sym}; k_in", f"{y_sym} -> ; k_out * {y_sym}"],
                [("k_in", float(th[1])), ("k_out", float(th[2]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, k_in_init, k_out_init], dtype=np.float64),
            lower=np.array(
                [1e-5 * y_scale, 1e-5 * y_scale / t_span, 1e-3 / t_span], dtype=np.float64
            ),
            upper=np.array(
                [2.0 * y_scale, 50.0 * y_scale / t_span, 30.0 / t_span], dtype=np.float64
            ),
            to_antimony=to_antimony_rise,
        )


class BiExponential(Object):
    """Two-compartment reversible exchange and clearance."""

    name = "BiExponential"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        y0 = float(rng.uniform(1.0, 5.0))
        beta = float(rng.uniform(0.35, 1.8)) / span
        alpha = beta * float(rng.uniform(5.0, 18.0))
        k3 = float(rng.uniform(beta + 0.15 * (alpha - beta), alpha - 0.15 * (alpha - beta)))
        return (
            y0
            * ((alpha - k3) * np.exp(-alpha * dt) + (k3 - beta) * np.exp(-beta * dt))
            / (alpha - beta)
        )

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            y0_init = float(np.clip(curve.height[0] * y_scale, 1e-3 * y_scale, 2.0 * y_scale))
            hot = curve.ride.hot_windows()
        else:
            y_mean = trace.scale.to_y(trace.u_mean)
            y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, 2.0 * y_scale))
            hot = ()

        if hot:
            tau_knee = max(hot[0][1], 0.2)
            k1_init = float(np.clip(1.5 / (tau_knee * t_span), 0.5 / t_span, 20.0 / t_span))
        else:
            k1_init = 4.0 / t_span
        k2_init = k1_init
        k3_init = max(0.3 * k1_init, 0.3 / t_span)

        def rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            y_val, x_val = float(s[0]), float(s[1])
            dy = -(th[1] + th[2]) * y_val + th[3] * x_val
            dx = th[2] * y_val - th[3] * x_val
            return np.array([dy, dx], dtype=np.float64)

        def fast_eval(t_q: FloatArray, th: FloatArray) -> FloatArray:
            dq = t_q - t0
            k1, k2, k3 = th[1], th[2], th[3]
            s_sum = k1 + k2 + k3
            disc = np.sqrt(max((k1 + k2 - k3) ** 2 + 4.0 * k2 * k3, 1e-18))
            alpha = 0.5 * (s_sum + disc)
            beta = 0.5 * (s_sum - disc)
            return (
                th[0]
                * ((alpha - k3) * np.exp(-alpha * dq) + (k3 - beta) * np.exp(-beta * dq))
                / (alpha - beta)
            )

        ode = ODEModel(
            state_names=(y_sym, "_X1"),
            param_names=("y0", "k1", "k2", "k3"),
            t0=t0,
            rhs=rhs,
            initial_state=lambda th: np.array([th[0], 0.0], dtype=np.float64),
            fast_eval=fast_eval,
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "biexponential_exchange",
                [(y_sym, float(th[0])), ("_X1", 0.0)],
                [
                    f"{y_sym} -> ; k1 * {y_sym}",
                    f"{y_sym} -> _X1; k2 * {y_sym}",
                    f"_X1 -> {y_sym}; k3 * _X1",
                ],
                [("k1", float(th[1])), ("k2", float(th[2])), ("k3", float(th[3]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, k1_init, k2_init, k3_init], dtype=np.float64),
            lower=np.array([1e-4 * y_scale, 1e-3 / t_span, 1e-3 / t_span, 1e-3 / t_span]),
            upper=np.array([3.0 * y_scale, 60.0 / t_span, 60.0 / t_span, 60.0 / t_span]),
            to_antimony=to_antimony,
        )


class Sqrt(Object):
    """Self-inhibited square-root accumulation (-> Y; k / (Y + k_eps))."""

    name = "Sqrt"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        y0 = float(rng.uniform(0.0, 0.25))
        eps = float(rng.uniform(0.02, 0.14))
        k = float(rng.uniform(0.8, 6.0)) / span
        return np.sqrt((y0 + eps) ** 2 + 2.0 * k * dt) - eps

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_ref = (
            trace.scale.to_y(curve.height)
            if curve is not None
            else trace.scale.to_y(trace.u_mean)
        )

        y0_init = float(np.clip(y_ref[0], 1e-4 * y_scale, y_scale))
        eps_init = 0.05 * y_scale
        if curve is not None:
            s0 = max(float(curve.slope[0]), 1e-4)
            s1 = max(float(curve.slope[-1]), 1e-4)
            ratio = s0 / s1
            if ratio > 1.15:
                est_eps = (float(y_ref[-1]) - ratio * y0_init) / (ratio - 1.0)
                if np.isfinite(est_eps):
                    eps_init = float(np.clip(est_eps, 0.005 * y_scale, 0.5 * y_scale))
        k_init = max(
            ((float(y_ref[-1]) + eps_init) ** 2 - (y0_init + eps_init) ** 2) / (2.0 * t_span),
            1e-3 * y_scale**2 / t_span,
        )

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "k", "k_eps"),
            t0=t0,
            rhs=lambda _t, s, th: np.array(
                [th[1] / (max(float(s[0]), 0.0) + th[2])], dtype=np.float64
            ),
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            fast_eval=lambda t_q, th: (
                np.sqrt((th[0] + th[2]) ** 2 + 2.0 * th[1] * (t_q - t0)) - th[2]
            ),
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "sqrt_growth",
                [(y_sym, float(th[0]))],
                [f"-> {y_sym}; k / ({y_sym} + k_eps)"],
                [("k", float(th[1])), ("k_eps", float(th[2]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, k_init, eps_init], dtype=np.float64),
            lower=np.array([1e-5 * y_scale, 1e-5 * y_scale**2 / t_span, 1e-3 * y_scale]),
            upper=np.array([2.0 * y_scale, 50.0 * y_scale**2 / t_span, 2.0 * y_scale]),
            to_antimony=to_antimony,
        )


class Log(Object):
    """Elovich logarithmic growth (-> Y; k0 * exp(-alpha * Y))."""

    name = "Log"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        y0 = float(rng.uniform(0.0, 0.25))
        alpha = float(rng.uniform(2.5, 8.0))
        k0 = float(rng.uniform(1.0, 12.0)) / span
        return y0 + np.log1p(alpha * k0 * np.exp(-alpha * y0) * dt) / alpha

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            y_ref = trace.scale.to_y(curve.height)
            y0_init = float(np.clip(y_ref[0], 1e-4 * y_scale, y_scale))
            slope_phys = curve.slope * (y_scale / t_span)
            k0_init = float(
                np.clip(float(np.max(slope_phys)), 1e-3 * y_scale / t_span, 30.0 * y_scale / t_span)
            )
            s0 = max(float(slope_phys[0]), 1e-6)
            s1 = max(float(slope_phys[-1]), 1e-6)
            dy = float(y_ref[-1] - y_ref[0])
            if s0 > s1 and dy > 1e-4 * y_scale:
                alpha_init = float(np.clip(np.log(s0 / s1) / dy, 0.5 / y_scale, 15.0 / y_scale))
            else:
                alpha_init = 4.0 / y_scale
        else:
            y_mean = trace.scale.to_y(trace.u_mean)
            y0_init = float(np.clip(y_mean[0], 1e-4 * y_scale, y_scale))
            alpha_init = 4.0 / y_scale
            raw_k0 = max(float(np.max(np.diff(y_mean) / np.diff(trace.t))), 1e-2 * y_scale / t_span)
            k0_init = float(
                np.clip(raw_k0, 1e-3 * y_scale / t_span, 30.0 * y_scale / t_span)
            )

        def rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            arg = float(np.clip(-th[2] * float(s[0]), -60.0, 5.0))
            return np.array([th[1] * np.exp(arg)], dtype=np.float64)

        def fast_eval(t_q: FloatArray, th: FloatArray) -> FloatArray:
            dq = t_q - t0
            return th[0] + np.log1p(th[2] * th[1] * np.exp(-th[2] * th[0]) * dq) / th[2]

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "k0", "alpha"),
            t0=t0,
            rhs=rhs,
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            fast_eval=fast_eval,
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "logarithmic_elovich",
                [(y_sym, float(th[0]))],
                [f"-> {y_sym}; k0 * exp(-alpha * {y_sym})"],
                [("k0", float(th[1])), ("alpha", float(th[2]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, k0_init, alpha_init], dtype=np.float64),
            lower=np.array([1e-5 * y_scale, 1e-4 * y_scale / t_span, 0.1 / y_scale]),
            upper=np.array([2.0 * y_scale, 100.0 * y_scale / t_span, 25.0 / y_scale]),
            to_antimony=to_antimony,
        )


__all__ = [
    "BiExponential",
    "Exponential",
    "Linear",
    "Log",
    "Sqrt",
]
