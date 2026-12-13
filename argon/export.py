"""Export: a fitted tree as an Antimony model, an ODE wherever the tree allows one.

Every transcendental node of a tree becomes a state with a rate rule; the chain rule writes
its derivative in terms of the states themselves:

    X = exp(g)      X' = X·g'
    X = ln(g)       X' = g'/g
    X = g^r         X' = r·X·g'/g
    S = sin(g)      S' = C·g',   C = cos(g),   C' = -S·g'

g and g' are written with every inner node replaced by its own state, so the right-hand sides
only hold states, numbers and time (through the lines a + b·t). Sums and products of states
are algebra, so the output is an assignment rule. One piece = a closed system of rate rules.

A concatenation is a switched system: piece j's states sit still (rate 0) until an event at
its knot switches them on, starting from their value at the knot (the event makes the solver
restart there instead of stepping blindly across the jump in the rates), and the output
switches piece at each knot with the glue offsets that keep it continuous (`piecewise`).
Nothing is compiled into one giant ODE.

All numbers are mapped back from the box: box time tau = (time - t0) / T, value
y = y0 + Y·(c + s·shape).

`check` simulates the file in libRoadRunner and compares it to the tree evaluated directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import sympy as sp
from sympy.printing.str import StrPrinter

from .fit import Fit
from .series import Series

TIME = sp.Symbol("time", real=True)
TOLERANCE = 0.005  # of the value range


@dataclass(frozen=True)
class State:
    name: str
    rate: sp.Expr
    start: float  # value at `since`
    since: float  # real time when the state starts moving


def _numeric_piece(piece, params: np.ndarray, tau: sp.Expr) -> sp.Expr:
    names: list[sp.Symbol] = []
    expr = piece.symbolic(tau, names)
    return expr.xreplace({n: sp.Float(float(v), 15) for n, v in zip(names, params, strict=True)})


def _nodes(expr: sp.Expr) -> list[sp.Expr]:
    """Transcendental nodes, innermost first."""
    out: list[sp.Expr] = []
    for e in sp.postorder_traversal(expr):
        transcendental = isinstance(e, (sp.exp, sp.log, sp.sin)) or (
            isinstance(e, sp.Pow) and not e.exp.is_Integer and e.base.has(TIME)
        )
        if transcendental and e not in out:
            out.append(e)
    return out


def _states(expr: sp.Expr, prefix: str, since: float) -> tuple[list[State], dict]:
    """Rate rules for every transcendental node of expr; returns (states, node -> symbol)."""
    states: list[State] = []
    sub: dict = {}

    def value_at(e: sp.Expr) -> float:
        return float(e.subs(TIME, since).evalf(17))

    for node in _nodes(expr):
        i = len(sub)
        g = node.args[0]
        dg = sp.diff(g, TIME).xreplace(sub)
        gx = g.xreplace(sub)
        if isinstance(node, sp.sin):
            s_sym, c_sym = sp.Symbol(f"{prefix}S{i}"), sp.Symbol(f"{prefix}C{i}")
            states.append(State(str(s_sym), c_sym * dg, value_at(node), since))
            states.append(State(str(c_sym), -s_sym * dg, value_at(sp.cos(g)), since))
            sub[node], sub[sp.cos(g)] = s_sym, c_sym
            continue
        x = sp.Symbol(f"{prefix}X{i}")
        if isinstance(node, sp.exp):
            rate = x * dg
        elif isinstance(node, sp.log):
            rate = dg / gx
        else:  # power g^r
            rate = node.exp * x * dg / gx
        states.append(State(str(x), rate, value_at(node), since))
        sub[node] = x
    return states, sub


def antimony(series: Series, fit: Fit, name: str = "argon") -> str:
    name = "argon_" + re.sub(r"\W", "_", name)
    model, p = fit.model, fit.params
    c, s, knots, _, pp = model.split(p)
    w, d = model.glue(p)
    tau = (TIME - series.t0) / series.T
    starts = [series.t0] + [float(series.time(k)) for k in knots]
    states: list[State] = []
    branches: list[sp.Expr] = []
    for j, piece in enumerate(model.pieces):
        expr = _numeric_piece(piece, pp[j], tau)
        st, sub = _states(expr, f"p{j + 1}_", starts[j])
        states += st
        branches.append(sp.Float(w[j], 15) * expr.xreplace(sub) + sp.Float(d[j], 15))
    if len(branches) == 1:
        shape = branches[0]
    else:
        args = [(b, TIME < sp.Float(k, 15)) for b, k in zip(branches[:-1], starts[1:], strict=True)]
        shape = sp.Piecewise(*args, (branches[-1], True))
    out = series.y0 + series.Y * (c + s * shape)

    lines = [
        f"// argon export: {model}",
        f"// {len(model.pieces)} piece(s), {len(states)} state(s); fitted on {series.n} dots",
        f"model {name}()",
    ]
    switches = sorted({st.since for st in states if st.since > series.t0})
    gate = {k: f"on{i + 2}" for i, k in enumerate(switches)}
    for st in states:
        rate = _ant(st.rate)
        if st.since in gate:
            rate = f"{gate[st.since]}*({rate})"
        lines.append(f"  {st.name}' = {rate}")
    lines.append(f"  y := {_ant(out)}")
    for st in states:
        lines.append(f"  {st.name} = {st.start!r}")
    for k, g in gate.items():  # an event switches each later piece on: the solver restarts there
        lines.append(f"  {g} = 0")
        lines.append(f"  at (time >= {k!r}): {g} = 1")
    lines.append("end")
    return "\n".join(lines) + "\n"


class _Antimony(StrPrinter):
    """sympy -> Antimony infix: ^ for powers, piecewise(value, condition, ..., otherwise)."""

    def _print_Pow(self, e):
        return f"({self._print(e.base)})^({self._print(e.exp)})"

    def _print_Piecewise(self, e):
        parts = []
        for val, cond in e.args:
            parts.append(self._print(val))
            if cond is not sp.true:
                parts.append(self._print(cond))
        return f"piecewise({', '.join(parts)})"


def _ant(e: sp.Expr) -> str:
    return _Antimony({"full_prec": False}).doprint(e)


def check(text: str, series: Series, fit: Fit, n: int = 401) -> float:
    """Largest gap between the simulated file and the tree, as a fraction of the value range."""
    import antimony as ant
    import roadrunner

    ant.clearPreviousLoads()
    if ant.loadAntimonyString(text) < 0:
        raise ValueError(ant.getLastError())
    rr = roadrunner.RoadRunner(ant.getSBMLString(ant.getMainModuleName()))
    rr.integrator.absolute_tolerance = 1e-12
    rr.integrator.relative_tolerance = 1e-10
    t = np.linspace(series.t[0], series.t[-1], n)
    sim = rr.simulate(times=t, selections=["time", "y"])
    tree = series.value(fit((t - series.t0) / series.T))
    return float(np.max(np.abs(np.asarray(sim["y"]) - tree)) / series.Y)
