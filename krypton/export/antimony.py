"""Singularity-free chain-rule Antimony (.ant) ODE exporter for any Krypton v3 AST.

Every chart becomes an autonomous ODE state in physical time:
  - EXP:  X = exp(g)       -> X' = X * g'        (baked u_max shift when scaled)
  - LN:   X = ln(g_safe)   -> X' = g' / g_safe   (baked dense-grid shift >= 1e-3)
  - POW:  X = g_safe^r     -> X' = r * X * g' / g_safe (baked dense-grid shift >= 1e-3)
  - SQR:  X = g^2          -> X' = 2 * g * g'    (singularity-free on all R!)
  - WAVE: S = sin(g), C = cos(g) -> S' = C * g', C' = -S * g'

For CONCAT at knot t_k, later segments rest at 0 until `at (time >= t_k)` initializes
their exact states and turns their rate switch on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krypton.stage2.fitting.fitter import FitResult
from krypton.grammar.ast import (
    Add,
    Affine,
    Concat,
    Exp,
    Leaf,
    Ln,
    Mul,
    Node,
    Pow,
    Sqr,
    Wave,
)
from krypton.grammar.eval_ast import EXP_CLAMP, POS_FLOOR
from krypton.stage1.preprocess.rail import Rail


def _fmt(v: float) -> str:
    return f"{float(v):.12g}"


def _flatten_add(node: Node) -> list[Node]:
    return _flatten_add(node.left) + _flatten_add(node.right) if isinstance(node, Add) else [node]


def _flatten_concat(node: Node) -> list[Node]:
    return _flatten_concat(node.left) + _flatten_concat(node.right) if isinstance(node, Concat) else [node]


@dataclass
class _Expr:
    val_expr: str  # Antimony expression for u(t)
    der_expr: str  # Antimony expression for du/dt (physical time)
    val_num: np.ndarray  # (1024,) numerical values on dense [0, 1] grid


def export_antimony(fit: FitResult, rail: Rail, *, model_name: str = "krypton_model") -> str:
    """Export a fitted Krypton AST to a self-contained Antimony (.ant) ODE string."""
    td = np.linspace(0.0, 1.0, 1024)
    t_min = rail.t_min
    t_span = rail.t_span
    y_min = rail.y_min
    y_span = rail.y_span
    inv_tspan = 1.0 / t_span
    tau_expr = f"((time - ({_fmt(t_min)})) / ({_fmt(t_span)}))"

    theta = np.asarray(fit.theta, dtype=np.float64)
    coefs = np.asarray(fit.coefs, dtype=np.float64)
    idx = [0]
    state_idx = [0]

    def _next() -> float:
        v = float(theta[idx[0]])
        idx[0] += 1
        return v

    def _new_state(prefix: str) -> str:
        name = f"{prefix}_{state_idx[0]}"
        state_idx[0] += 1
        return name

    lines: list[str] = [
        f"// Krypton v3 autonomous ODE export: {fit.ast.pretty()}",
        f"model {model_name}()",
        "",
    ]
    rate_lines: list[str] = []
    init_lines: list[str] = []
    event_lines: list[str] = []

    def _compile(
        node: Node,
        *,
        sw_var: str | None,
        t0_idx: int,
        drop_const: bool = False,
        in_wave: bool = False,
        is_scaled: bool = True,
    ) -> _Expr:
        mul_sw = f"({sw_var}) * " if sw_var is not None else ""

        if isinstance(node, Leaf):
            if in_wave:
                w, ph = _next(), _next()
                v_num = w * td + ph
                v_expr = f"(({_fmt(w)}) * {tau_expr} + ({_fmt(ph)}))"
                d_expr = f"({_fmt(w * inv_tspan)})"
                return _Expr(v_expr, d_expr, v_num)
            if drop_const:
                a = _next()
                v_num = a * td
                return _Expr(f"(({_fmt(a)}) * {tau_expr})", f"({_fmt(a * inv_tspan)})", v_num)
            a, b = _next(), _next()
            v_num = a * td + b
            return _Expr(
                f"(({_fmt(a)}) * {tau_expr} + ({_fmt(b)}))",
                f"({_fmt(a * inv_tspan)})",
                v_num,
            )

        if isinstance(node, Affine):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=True)
            if in_wave:
                w, ph = _next(), _next()
                return _Expr(
                    f"(({_fmt(w)}) * {ch.val_expr} + ({_fmt(ph)}))",
                    f"(({_fmt(w)}) * {ch.der_expr})",
                    w * ch.val_num + ph,
                )
            if drop_const:
                w = _next()
                return _Expr(f"(({_fmt(w)}) * {ch.val_expr})", f"(({_fmt(w)}) * {ch.der_expr})", w * ch.val_num)
            w, c = _next(), _next()
            return _Expr(
                f"(({_fmt(w)}) * {ch.val_expr} + ({_fmt(c)}))",
                f"(({_fmt(w)}) * {ch.der_expr})",
                w * ch.val_num + c,
            )

        if isinstance(node, Exp):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=is_scaled, in_wave=False, is_scaled=False)
            u_shift = float(np.max(ch.val_num)) if is_scaled else 0.0
            v_num = np.exp(np.clip(ch.val_num - u_shift, -EXP_CLAMP, EXP_CLAMP))
            x = _new_state("Xexp")
            x_init = float(v_num[t0_idx])
            rate_lines.append(f"  {x}' = {mul_sw}{x} * ({ch.der_expr});")
            init_lines.append(f"  {x} = {_fmt(x_init if sw_var is None else 0.0)};")
            if sw_var is not None:
                event_lines.append(f"{x} = {_fmt(x_init)}")
            return _Expr(x, f"({mul_sw}{x} * ({ch.der_expr}))", v_num)

        if isinstance(node, Ln):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=True, in_wave=False, is_scaled=False)
            delta = _next()
            u_min = float(np.min(ch.val_num))
            c_shift = -u_min + float(np.exp(np.clip(delta, -8.0, 4.0))) + POS_FLOOR
            u_safe = np.maximum(ch.val_num + c_shift, POS_FLOOR)
            v_num = np.log(u_safe)
            x = _new_state("Xln")
            x_init = float(v_num[t0_idx])
            g_safe_expr = f"({ch.val_expr} + ({_fmt(c_shift)}))"
            rate_lines.append(f"  {x}' = {mul_sw}({ch.der_expr}) / ({g_safe_expr});")
            init_lines.append(f"  {x} = {_fmt(x_init if sw_var is None else 0.0)};")
            if sw_var is not None:
                event_lines.append(f"{x} = {_fmt(x_init)}")
            return _Expr(x, f"({mul_sw}({ch.der_expr}) / ({g_safe_expr}))", v_num)

        if isinstance(node, Pow):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=True, in_wave=False, is_scaled=False)
            delta = _next()
            r = float(np.clip(_next(), -6.0, 6.0))
            u_min = float(np.min(ch.val_num))
            c_shift = -u_min + float(np.exp(np.clip(delta, -8.0, 4.0))) + POS_FLOOR
            u_safe = np.maximum(ch.val_num + c_shift, POS_FLOOR)
            v_num = np.exp(np.clip(r * np.log(u_safe), -EXP_CLAMP, EXP_CLAMP))
            x = _new_state("Xpow")
            x_init = float(v_num[t0_idx])
            g_safe_expr = f"({ch.val_expr} + ({_fmt(c_shift)}))"
            rate_lines.append(f"  {x}' = {mul_sw}({_fmt(r)}) * {x} * ({ch.der_expr}) / ({g_safe_expr});")
            init_lines.append(f"  {x} = {_fmt(x_init if sw_var is None else 0.0)};")
            if sw_var is not None:
                event_lines.append(f"{x} = {_fmt(x_init)}")
            return _Expr(x, f"({mul_sw}({_fmt(r)}) * {x} * ({ch.der_expr}) / ({g_safe_expr}))", v_num)

        if isinstance(node, Sqr):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=False)
            v_num = ch.val_num * ch.val_num
            x = _new_state("Xsqr")
            x_init = float(v_num[t0_idx])
            rate_lines.append(f"  {x}' = {mul_sw}2 * ({ch.val_expr}) * ({ch.der_expr});")
            init_lines.append(f"  {x} = {_fmt(x_init if sw_var is None else 0.0)};")
            if sw_var is not None:
                event_lines.append(f"{x} = {_fmt(x_init)}")
            return _Expr(x, f"({mul_sw}2 * ({ch.val_expr}) * ({ch.der_expr}))", v_num)

        if isinstance(node, Wave):
            ch = _compile(node.child, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=True, is_scaled=False)
            s_num = np.sin(ch.val_num)
            c_num = np.cos(ch.val_num)
            s_name = _new_state("Ssin")
            c_name = _new_state("Ccos")
            s_init, c_init = float(s_num[t0_idx]), float(c_num[t0_idx])
            rate_lines.append(f"  {s_name}' = {mul_sw}{c_name} * ({ch.der_expr});")
            rate_lines.append(f"  {c_name}' = {mul_sw}(-{s_name}) * ({ch.der_expr});")
            init_lines.append(f"  {s_name} = {_fmt(s_init if sw_var is None else 0.0)};")
            init_lines.append(f"  {c_name} = {_fmt(c_init if sw_var is None else 0.0)};")
            if sw_var is not None:
                event_lines.append(f"{s_name} = {_fmt(s_init)}")
                event_lines.append(f"{c_name} = {_fmt(c_init)}")
            return _Expr(s_name, f"({mul_sw}{c_name} * ({ch.der_expr}))", s_num)

        if isinstance(node, Add):
            terms = _flatten_add(node)
            val_parts = []
            der_parts = []
            acc_num = np.zeros_like(td)
            for tn in terms:
                ch = _compile(tn, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=True)
                w = _next()
                val_parts.append(f"(({_fmt(w)}) * {ch.val_expr})")
                der_parts.append(f"(({_fmt(w)}) * {ch.der_expr})")
                acc_num = acc_num + w * ch.val_num
            if not drop_const:
                c = _next()
                val_parts.append(f"({_fmt(c)})")
                acc_num = acc_num + c
            return _Expr(f"({' + '.join(val_parts)})", f"({' + '.join(der_parts)})", acc_num)

        if isinstance(node, Mul):
            le = _compile(node.left, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=is_scaled)
            re = _compile(node.right, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=is_scaled)
            return _Expr(
                f"({le.val_expr} * {re.val_expr})",
                f"({le.der_expr} * {re.val_expr} + {le.val_expr} * {re.der_expr})",
                le.val_num * re.val_num,
            )

        raise ValueError(f"Unexpected node in export_antimony: {type(node)}")

    def _compile_root_seg(seg: Node, sw_var: str | None, t0_idx: int) -> list[_Expr]:
        if isinstance(seg, Leaf):
            return [_Expr(tau_expr, f"({_fmt(inv_tspan)})", td)]
        if isinstance(seg, Add):
            out = []
            for term in _flatten_add(seg):
                if isinstance(term, Leaf):
                    out.append(_Expr(tau_expr, f"({_fmt(inv_tspan)})", td))
                else:
                    out.append(_compile(term, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=True))
            return out
        return [_compile(seg, sw_var=sw_var, t0_idx=t0_idx, drop_const=False, in_wave=False, is_scaled=True)]

    col_exprs: list[str] = []
    events_block: list[str] = []

    if isinstance(fit.ast, Concat):
        segs = _flatten_concat(fit.ast)
        knots = sorted([_next() for _ in range(len(segs) - 1)])
        for s_idx, seg in enumerate(segs):
            lo_k = 0.0 if s_idx == 0 else knots[s_idx - 1]
            hi_k = 1.0 if s_idx == len(segs) - 1 else knots[s_idx]
            t0_idx = int(np.argmin(np.abs(td - lo_k)))
            t1_idx = int(np.argmin(np.abs(td - hi_k)))
            sw_var = f"sw_{s_idx}"
            init_lines.append(f"  {sw_var} = {1 if s_idx == 0 else 0};")
            event_lines.clear()
            seg_cols = _compile_root_seg(seg, sw_var=sw_var, t0_idx=t0_idx)
            if s_idx > 0:
                t_on = t_min + lo_k * t_span
                assigns = "; ".join([f"{sw_var} = 1"] + event_lines)
                events_block.append(f"  at (time >= {_fmt(t_on)}): {assigns};")
            if s_idx < len(segs) - 1:
                t_off = t_min + hi_k * t_span
                events_block.append(f"  at (time >= {_fmt(t_off)}): {sw_var} = 0;")
            for ce in seg_cols:
                f_lo = float(ce.val_num[t0_idx])
                f_hi = float(ce.val_num[t1_idx])
                # Active on [lo_k, hi_k], 0 before lo_k, constant (f_hi - f_lo) after hi_k
                if s_idx == 0:
                    col_exprs.append(f"piecewise({ce.val_expr} - ({_fmt(f_lo)}), time < {_fmt(t_min + hi_k * t_span)}, {_fmt(f_hi - f_lo)})")
                elif s_idx == len(segs) - 1:
                    col_exprs.append(f"piecewise(0, time < {_fmt(t_min + lo_k * t_span)}, {ce.val_expr} - ({_fmt(f_lo)}))")
                else:
                    col_exprs.append(
                        f"piecewise(0, time < {_fmt(t_min + lo_k * t_span)}, "
                        f"{ce.val_expr} - ({_fmt(f_lo)}), time < {_fmt(t_min + hi_k * t_span)}, "
                        f"{_fmt(f_hi - f_lo)})"
                    )
    else:
        seg_cols = _compile_root_seg(fit.ast, sw_var=None, t0_idx=0)
        col_exprs = [ce.val_expr for ce in seg_cols]

    # Assemble physical output y = y_min + y_span * (c_0 + sum c_j * col_j)
    box_terms = [f"({_fmt(coefs[0])})"] + [
        f"(({_fmt(coefs[j + 1])}) * ({expr}))" for j, expr in enumerate(col_exprs)
    ]
    y_box_expr = " + ".join(box_terms)
    y_phys_expr = f"({_fmt(y_min)}) + ({_fmt(y_span)}) * ({y_box_expr})"

    if rate_lines:
        lines.append("  // Rate rules")
        lines.extend(rate_lines)
        lines.append("")
    if init_lines:
        lines.append("  // Initial conditions")
        lines.extend(init_lines)
        lines.append("")
    if events_block:
        lines.append("  // Switching events")
        lines.extend(events_block)
        lines.append("")
    lines.append("  // Observable")
    lines.append(f"  y := {y_phys_expr};")
    lines.append("end")
    return "\n".join(lines) + "\n"
