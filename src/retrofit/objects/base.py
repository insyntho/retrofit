"""Base protocol and Radau ODE integration helpers for pure-math Objects."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from retrofit.antimony import sanitize_symbol
from retrofit.types import FloatArray, TraceData

if TYPE_CHECKING:
    from retrofit.curve.builder import Curve


@dataclass(frozen=True, slots=True)
class ODEModel:
    """Simulatable ODE specification paired with a candidate Object fit."""

    state_names: tuple[str, ...]
    param_names: tuple[str, ...]
    t0: float
    rhs: Callable[[float, FloatArray, FloatArray], FloatArray]
    initial_state: Callable[[FloatArray], FloatArray]
    output_index: int = 0
    fast_eval: Callable[[FloatArray, FloatArray], FloatArray] | None = None
    jac: Callable[[float, FloatArray, FloatArray], FloatArray] | None = None


@dataclass(frozen=True, slots=True)
class ObjectBuild:
    """Configured ODE problem, parameter bounds, warm start, and Antimony serializer."""

    ode: ODEModel
    theta0: FloatArray
    lower: FloatArray
    upper: FloatArray
    to_antimony: Callable[[FloatArray], str]


class Object(ABC):
    """Base class for a decoupled pure-math dynamical shape Object."""

    name: str

    @abstractmethod
    def sample_synthetic(self, rng: np.random.Generator, t: FloatArray) -> FloatArray:
        """Sample a clean positive curve y(t) with characteristic features inside [t[0], t[-1]]."""

    @abstractmethod
    def build_ode(self, trace: TraceData, curve: "Curve | None" = None) -> ObjectBuild:
        """Build ODEModel, landmark warm-start, parameter bounds, and Antimony formatter."""


def resolve_input_symbol(trace: TraceData) -> tuple[str, float | None]:
    """Return sanitized primary input symbol (or '_X1') and its finite t0 concentration if any."""
    if not trace.inputs:
        return "_X1", None
    raw_name, values = next(iter(trace.inputs.items()))
    sym = sanitize_symbol(raw_name)
    if sym == sanitize_symbol(trace.output_name):
        sym = f"{sym}_in"
    t0_val = float(values[0]) if np.isfinite(values[0]) and float(values[0]) > 0.0 else None
    return sym, t0_val


def integrate_ode(
    ode: ODEModel,
    t_eval: FloatArray,
    theta: FloatArray,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_evals: int = 2500,
) -> FloatArray:
    """Integrate an ODEModel forward with SciPy Radau and return the output trajectory."""
    y0 = np.asarray(ode.initial_state(theta), dtype=np.float64)
    t_start = float(ode.t0)
    t_end = max(float(t_eval[-1]), t_start + 1e-12)
    eval_count = 0

    def wrapped_rhs(t: float, s: FloatArray, th: FloatArray) -> FloatArray:
        nonlocal eval_count
        eval_count += 1
        if eval_count > max_evals:
            raise RuntimeError("Radau evaluation cap exceeded")
        return ode.rhs(t, s, th)

    sol = solve_ivp(
        wrapped_rhs,
        (t_start, t_end),
        y0,
        args=(theta,),
        t_eval=t_eval,
        method="Radau",
        jac=ode.jac,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success or sol.y.shape[1] != t_eval.size:
        raise RuntimeError(f"Radau integration failed: {sol.message}")
    return np.maximum(sol.y[ode.output_index], 0.0)
