"""Nonlinear saturation and cooperative Objects: MichaelisMenten, Logistic, Gompertz, Hill."""

import numpy as np
from scipy.special import wrightomega

from retrofit.antimony import format_antimony_model, sanitize_symbol
from retrofit.objects.base import (
    Object,
    ObjectBuild,
    ODEModel,
    integrate_ode,
    resolve_input_symbol,
)
from retrofit.types import FloatArray, ScanResult, TraceData


class MichaelisMenten(Object):
    """Enzymatic saturating clearance (Y -> ; V*Y/(K+Y)) or uptake (U -> Y; V*U/(K+U))."""

    name = "MichaelisMenten"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        k_m = float(rng.uniform(0.15, 0.75))
        if rng.random() < 0.55:
            y0 = float(rng.uniform(1.0, 2.5))
            v_max = float(rng.uniform(1.1, 3.0)) * y0 / span
            return k_m * wrightomega(np.log(y0 / k_m) + (y0 - v_max * dt) / k_m)
        y0 = float(rng.uniform(0.0, 0.2))
        u0 = float(rng.uniform(1.0, 2.5))
        v_max = float(rng.uniform(1.1, 3.0)) * u0 / span
        u_rem = k_m * wrightomega(np.log(u0 / k_m) + (u0 - v_max * dt) / k_m)
        return y0 + (u0 - u_rem)

    def build_ode(self, trace: TraceData, scan: ScanResult) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_mean = trace.scale.to_y(trace.u_mean)
        rising = bool(trace.u_mean[-1] > trace.u_mean[0])

        if not rising:
            y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, 2.0 * y_scale))
            k_init = 0.35 * y_scale
            slopes = np.abs(np.diff(y_mean) / np.diff(trace.t))
            v_init = float(
                np.clip(np.max(slopes) * 1.2, 0.05 * y_scale / t_span, 15.0 * y_scale / t_span)
            )

            ode = ODEModel(
                state_names=(y_sym,),
                param_names=("y0", "V", "K"),
                t0=t0,
                rhs=lambda _t, s, th: np.array(
                    [-th[1] * max(float(s[0]), 0.0) / (th[2] + max(float(s[0]), 0.0))],
                    dtype=np.float64,
                ),
                initial_state=lambda th: np.array([th[0]], dtype=np.float64),
                fast_eval=lambda t_q, th: (
                    th[2]
                    * wrightomega(np.log(th[0] / th[2]) + (th[0] - th[1] * (t_q - t0)) / th[2])
                ),
            )

            def to_antimony_fall(th: FloatArray) -> str:
                return format_antimony_model(
                    "michaelis_menten_clearance",
                    [(y_sym, float(th[0]))],
                    [f"{y_sym} -> ; V * {y_sym} / (K + {y_sym})"],
                    [("V", float(th[1])), ("K", float(th[2]))],
                )

            return ObjectBuild(
                ode=ode,
                theta0=np.array([y0_init, v_init, k_init], dtype=np.float64),
                lower=np.array([1e-4 * y_scale, 1e-4 * y_scale / t_span, 1e-3 * y_scale]),
                upper=np.array([3.0 * y_scale, 50.0 * y_scale / t_span, 15.0 * y_scale]),
                to_antimony=to_antimony_fall,
            )

        u_sym, u0_given = resolve_input_symbol(trace)
        y0_init = float(np.clip(y_mean[0], 1e-4 * y_scale, y_scale))
        u0_init = (
            u0_given
            if u0_given is not None
            else max(float(y_mean[-1] - y0_init) * 1.15, 0.2 * y_scale)
        )
        k_init = 0.35 * u0_init
        slopes = np.abs(np.diff(y_mean) / np.diff(trace.t))
        v_init = float(
            np.clip(np.max(slopes) * 1.2, 0.05 * y_scale / t_span, 15.0 * y_scale / t_span)
        )

        def rhs_rise(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            u_pos = max(float(s[0]), 0.0)
            rate = th[2] * u_pos / (th[3] + u_pos)
            return np.array([-rate, rate], dtype=np.float64)

        def fast_rise(t_q: FloatArray, th: FloatArray) -> FloatArray:
            dq = t_q - t0
            u_rem = th[3] * wrightomega(np.log(th[1] / th[3]) + (th[1] - th[2] * dq) / th[3])
            return th[0] + (th[1] - u_rem)

        ode = ODEModel(
            state_names=(u_sym, y_sym),
            param_names=("y0", "u0", "V", "K"),
            t0=t0,
            rhs=rhs_rise,
            initial_state=lambda th: np.array([th[1], th[0]], dtype=np.float64),
            output_index=1,
            fast_eval=fast_rise,
        )

        def to_antimony_rise(th: FloatArray) -> str:
            return format_antimony_model(
                "michaelis_menten_uptake",
                [(u_sym, float(th[1])), (y_sym, float(th[0]))],
                [f"{u_sym} -> {y_sym}; V * {u_sym} / (K + {u_sym})"],
                [("V", float(th[2])), ("K", float(th[3]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, u0_init, v_init, k_init], dtype=np.float64),
            lower=np.array(
                [1e-5 * y_scale, 1e-3 * y_scale, 1e-4 * y_scale / t_span, 1e-3 * y_scale]
            ),
            upper=np.array(
                [
                    2.0 * y_scale,
                    10.0 * max(u0_init, y_scale),
                    50.0 * y_scale / t_span,
                    15.0 * y_scale,
                ]
            ),
            to_antimony=to_antimony_rise,
        )


class Logistic(Object):
    """Symmetric S-shaped self-limiting growth (-> Y; r * Y * (1 - Y / K))."""

    name = "Logistic"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        k_cap = float(rng.uniform(0.8, 2.0))
        ratio = float(rng.uniform(8.0, 60.0))
        t_inflect = float(rng.uniform(0.25, 0.72)) * span
        r = np.log(ratio) / t_inflect
        return k_cap / (1.0 + ratio * np.exp(-r * dt))

    def build_ode(self, trace: TraceData, scan: ScanResult) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_mean = trace.scale.to_y(trace.u_mean)

        y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, 0.9 * y_scale))
        k_init = max(float(np.max(y_mean)) * 1.03, y0_init * 1.2)
        max_slope = max(float(np.max(np.diff(y_mean) / np.diff(trace.t))), 1e-2 * y_scale / t_span)
        r_init = float(np.clip(4.0 * max_slope / k_init, 0.5 / t_span, 20.0 / t_span))

        def fast_eval(t_q: FloatArray, th: FloatArray) -> FloatArray:
            dq = t_q - t0
            return th[2] / (1.0 + (th[2] / th[0] - 1.0) * np.exp(-th[1] * dq))

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "r", "K"),
            t0=t0,
            rhs=lambda _t, s, th: np.array(
                [th[1] * max(float(s[0]), 0.0) * (1.0 - max(float(s[0]), 0.0) / th[2])],
                dtype=np.float64,
            ),
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            fast_eval=fast_eval,
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "logistic_growth",
                [(y_sym, float(th[0]))],
                [f"-> {y_sym}; r * {y_sym} * (1 - {y_sym} / K)"],
                [("r", float(th[1])), ("K", float(th[2]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, r_init, k_init], dtype=np.float64),
            lower=np.array([1e-4 * y_scale, 0.05 / t_span, 0.2 * y_scale]),
            upper=np.array([2.0 * y_scale, 40.0 / t_span, 5.0 * y_scale]),
            to_antimony=to_antimony,
        )


class Gompertz(Object):
    """Asymmetric S-shaped growth with inflection at 1/e of plateau (-> Y; r * Y * ln(K / Y))."""

    name = "Gompertz"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        dt = t - t[0]
        span = max(float(t[-1] - t[0]), 1e-6)
        k_cap = float(rng.uniform(0.8, 2.0))
        y0_frac = float(rng.uniform(0.01, 0.12))
        t_inflect = float(rng.uniform(0.20, 0.65)) * span
        r = np.log(-np.log(y0_frac)) / t_inflect
        return k_cap * np.power(y0_frac, np.exp(-r * dt))

    def build_ode(self, trace: TraceData, scan: ScanResult) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_mean = trace.scale.to_y(trace.u_mean)

        y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, 0.9 * y_scale))
        k_init = max(float(np.max(y_mean)) * 1.03, y0_init * 1.2)
        max_slope = max(float(np.max(np.diff(y_mean) / np.diff(trace.t))), 1e-2 * y_scale / t_span)
        r_init = float(np.clip(np.e * max_slope / k_init, 0.5 / t_span, 20.0 / t_span))
        eps = 1e-8 * y_scale

        def rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            y_pos = max(float(s[0]), eps)
            return np.array([th[1] * y_pos * np.log(max(th[2] / y_pos, 1e-9))], dtype=np.float64)

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "r", "K"),
            t0=t0,
            rhs=rhs,
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            fast_eval=lambda t_q, th: th[2] * np.power(th[0] / th[2], np.exp(-th[1] * (t_q - t0))),
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "gompertz_growth",
                [(y_sym, float(th[0]))],
                [f"-> {y_sym}; r * {y_sym} * ln(K / {y_sym})"],
                [("r", float(th[1])), ("K", float(th[2]))],
            )

        return ObjectBuild(
            ode=ode,
            theta0=np.array([y0_init, r_init, k_init], dtype=np.float64),
            lower=np.array([1e-4 * y_scale, 0.05 / t_span, 0.2 * y_scale]),
            upper=np.array([2.0 * y_scale, 40.0 / t_span, 5.0 * y_scale]),
            to_antimony=to_antimony,
        )


class Hill(Object):
    """Cooperative auto-activating switch + linear turnover."""

    name = "Hill"

    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        span = max(float(t[-1] - t[0]), 1e-6)
        n = float(rng.uniform(2.5, 5.5))
        y_hi = float(rng.uniform(0.9, 1.8))
        k_half = y_hi * float(rng.uniform(0.25, 0.42))
        d = float(rng.uniform(5.5, 9.5)) / span
        v_max = d * y_hi

        alphas = np.linspace(0.0, 1.0, 200)
        deficit = float(np.max(alphas - (v_max / (d * k_half)) * (alphas**n) / (1.0 + alphas**n)))
        margin = float(rng.uniform(0.06, 0.16))
        kb = d * k_half * max(deficit + margin, 0.05)
        y0 = float(rng.uniform(0.01, 0.15)) * k_half

        def rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            y_pos = max(float(s[0]), 0.0)
            yn = y_pos ** th[4]
            return np.array(
                [th[1] + th[2] * yn / (th[3] ** th[4] + yn) - th[5] * y_pos],
                dtype=np.float64,
            )

        ode = ODEModel(
            state_names=("Y",),
            param_names=("y0", "kb", "V", "K", "n", "d"),
            t0=float(t[0]),
            rhs=rhs,
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
        )
        theta = np.array([y0, kb, v_max, k_half, n, d], dtype=np.float64)
        return integrate_ode(ode, t, theta)

    def build_ode(self, trace: TraceData, scan: ScanResult) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        y_mean = trace.scale.to_y(trace.u_mean)

        y_lo = float(np.min(y_mean))
        y_hi = float(np.max(y_mean))
        y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, y_scale))
        d_init = 5.0 / t_span
        kb_init = max(y_lo * d_init, 1e-3 * y_scale / t_span)
        v_init = max((y_hi - y_lo) * d_init * 1.1, 0.1 * y_scale / t_span)
        k_init = float(np.clip(0.5 * (y_lo + y_hi), 0.1 * y_scale, 0.9 * y_scale))

        def rhs(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            y_pos = max(float(s[0]), 0.0)
            yn = y_pos ** th[4]
            return np.array(
                [th[1] + th[2] * yn / (th[3] ** th[4] + yn) - th[5] * y_pos],
                dtype=np.float64,
            )

        def jac(_t: float, s: FloatArray, th: FloatArray) -> FloatArray:
            y_pos = max(float(s[0]), 0.0)
            n_val = float(th[4])
            k_n = float(th[3]) ** n_val
            y_n = y_pos**n_val
            y_nm1 = y_pos ** (n_val - 1.0) if y_pos > 0.0 else 0.0
            denom = k_n + y_n
            df_dy = float(th[2]) * n_val * k_n * y_nm1 / (denom * denom) - float(th[5])
            return np.array([[df_dy]], dtype=np.float64)

        ode = ODEModel(
            state_names=(y_sym,),
            param_names=("y0", "kb", "V", "K", "n", "d"),
            t0=t0,
            rhs=rhs,
            initial_state=lambda th: np.array([th[0]], dtype=np.float64),
            jac=jac,
        )

        def to_antimony(th: FloatArray) -> str:
            return format_antimony_model(
                "hill_switch",
                [(y_sym, float(th[0]))],
                [
                    f"-> {y_sym}; kb + V * {y_sym}^n / (K^n + {y_sym}^n)",
                    f"{y_sym} -> ; d * {y_sym}",
                ],
                [
                    ("kb", float(th[1])),
                    ("V", float(th[2])),
                    ("K", float(th[3])),
                    ("n", float(th[4])),
                    ("d", float(th[5])),
                ],
            )

        theta0 = np.array([y0_init, kb_init, v_init, k_init, 3.0, d_init], dtype=np.float64)
        lower = np.array(
            [
                1e-4 * y_scale,
                1e-5 * y_scale / t_span,
                1e-3 * y_scale / t_span,
                0.05 * y_scale,
                1.2,
                0.1 / t_span,
            ]
        )
        upper = np.array(
            [
                2.0 * y_scale,
                10.0 * y_scale / t_span,
                60.0 * y_scale / t_span,
                2.5 * y_scale,
                8.0,
                30.0 / t_span,
            ]
        )
        return ObjectBuild(
            ode=ode, theta0=theta0, lower=lower, upper=upper, to_antimony=to_antimony
        )


__all__ = ["Gompertz", "Hill", "Logistic", "MichaelisMenten"]
