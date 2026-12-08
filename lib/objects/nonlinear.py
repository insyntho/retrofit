"""Nonlinear switch Objects: Logistic and Hill."""

from typing import TYPE_CHECKING

import numpy as np

from lib.antimony import format_antimony_model, sanitize_symbol
from lib.objects.base import (
    Object,
    ObjectBuild,
    ODEModel,
    integrate_ode,
)
from lib.types import FloatArray, TraceData

if TYPE_CHECKING:
    from lib.curve.builder import Curve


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

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            y_str = trace.scale.to_y(curve.height)
            y0_init = float(np.clip(y_str[0], 1e-3 * y_scale, 0.9 * y_scale))
            k_init = max(float(np.max(y_str)) * 1.03, y0_init * 1.2)
            slope_phys = curve.slope * (y_scale / t_span)
            if curve.inflections:
                s_inf = float(np.interp(curve.inflections[0], curve.time, slope_phys))
                max_slope = max(s_inf, float(np.max(slope_phys)), 1e-2 * y_scale / t_span)
            else:
                max_slope = max(float(np.max(slope_phys)), 1e-2 * y_scale / t_span)
        else:
            y_mean = trace.scale.to_y(trace.u_mean)
            y0_init = float(np.clip(y_mean[0], 1e-3 * y_scale, 0.9 * y_scale))
            k_init = max(float(np.max(y_mean)) * 1.03, y0_init * 1.2)
            max_slope = max(
                float(np.max(np.diff(y_mean) / np.diff(trace.t))), 1e-2 * y_scale / t_span
            )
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

    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        t0 = trace.scale.t0
        t_span = max(trace.scale.t_span, 1e-6)
        y_scale = trace.scale.y_scale
        y_sym = sanitize_symbol(trace.output_name)
        if curve is not None:
            y_str = trace.scale.to_y(curve.height)
            y_lo = float(np.min(y_str))
            y_hi = float(np.max(y_str))
            y0_init = float(np.clip(y_str[0], 1e-3 * y_scale, y_scale))
            d_init = 5.0 / t_span
            kb_init = max(y_lo * d_init, 1e-3 * y_scale / t_span)
            v_init = max((y_hi - y_lo) * d_init * 1.1, 0.1 * y_scale / t_span)
            if curve.inflections:
                y_inf = float(np.interp(curve.inflections[0], curve.time, y_str))
                k_init = float(np.clip(y_inf, 0.1 * y_scale, 0.9 * y_scale))
            else:
                k_init = float(np.clip(0.5 * (y_lo + y_hi), 0.1 * y_scale, 0.9 * y_scale))
        else:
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


__all__ = ["Hill", "Logistic"]
