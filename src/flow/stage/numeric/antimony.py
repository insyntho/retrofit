"""Stage II Antimony (.ant) exporter for verified ODE, switched, and closed-form models."""

from __future__ import annotations

import math
import re
from typing import Any

from lib.gauge import GaugeSlice
from lib.grammar import (
    ENV_EXP,
    EXP,
    LINE,
    LOGISTIC,
    OP_ADD2,
    OP_ADD3,
    OP_ADD_OSC,
    OP_ATOM,
    OP_MUL_OSC,
    WAVE,
)
from src.flow.stage.numeric.score import ScoredCandidate


def _safe_model_id(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"retrofit_{cleaned}"
    return cleaned


def _f(val: float) -> str:
    return f"{float(val):.8g}"


def _term_antimony_expr(
    tm: dict[str, Any],
    time_expr: str,
    prefix: str,
    idx: int,
    params: list[tuple[str, float]],
) -> str:
    """Emit one Antimony expression term and append its named parameters."""
    kind = tm["kind"]
    p = f"{prefix}t{idx}_"

    if kind == "line":
        pa = f"{p}a"
        params.append((pa, float(tm["a"])))
        return f"({pa} * {time_expr})"

    if kind == "log":
        pa, pd = f"{p}a", f"{p}d"
        params.extend([(pa, float(tm["a"])), (pd, float(tm["d"]))])
        return f"({pa} * ln({time_expr} + {pd}))"

    if kind == "exp":
        pa, pk = f"{p}a", f"{p}k"
        params.extend([(pa, float(tm["a"])), (pk, float(tm["k"]))])
        return f"({pa} * exp({pk} * {time_expr}))"

    if kind == "logistic":
        pa, pk, pc = f"{p}a", f"{p}k", f"{p}c"
        params.extend([(pa, float(tm["a"])), (pk, float(tm["k"])), (pc, float(tm["c"]))])
        return f"({pa} / (1 + exp(-{pk} * ({time_expr} - {pc}))))"

    if kind == "hill":
        pa, pn, pK = f"{p}a", f"{p}n", f"{p}K"
        params.extend([(pa, float(tm["a"])), (pn, float(tm["n"])), (pK, float(tm["K"]))])
        return f"({pa} * ({time_expr})^{pn} / ({pK}^{pn} + ({time_expr})^{pn}))"

    if kind == "pow":
        pa, pd, pr = f"{p}a", f"{p}d", f"{p}r"
        params.extend([(pa, float(tm["a"])), (pd, float(tm["d"])), (pr, float(tm["r"]))])
        return f"({pa} * ({time_expr} + {pd})^{pr})"

    if kind == "gauss":
        pa, pc, pw = f"{p}a", f"{p}c", f"{p}w"
        params.extend([(pa, float(tm["a"])), (pc, float(tm["c"])), (pw, float(tm["w"]))])
        return f"({pa} * exp(-0.5 * (({time_expr} - {pc}) / {pw})^2))"

    if kind == "lognorm":
        pa, pd, pmu, pw = f"{p}a", f"{p}d", f"{p}mu", f"{p}w"
        params.extend(
            [
                (pa, float(tm["a"])),
                (pd, float(tm["d"])),
                (pmu, float(tm["mu"])),
                (pw, float(tm["w"])),
            ]
        )
        return f"({pa} * exp(-0.5 * ((ln({time_expr} + {pd}) - {pmu}) / {pw})^2))"

    if kind == "gamma":
        pa, pr, pk = f"{p}a", f"{p}r", f"{p}k"
        params.extend([(pa, float(tm["a"])), (pr, float(tm["r"])), (pk, float(tm["k"]))])
        return f"({pa} * ({time_expr})^{pr} * exp(-{pk} * {time_expr}))"

    if kind == "wave":
        pa, pw, pphi = f"{p}a", f"{p}w", f"{p}phi"
        params.extend([(pa, float(tm["a"])), (pw, float(tm["w"])), (pphi, float(tm["phi"]))])
        return f"({pa} * sin({pw} * {time_expr} + {pphi}))"

    if kind == "logwave":
        pa, pw, pd, pphi = f"{p}a", f"{p}w", f"{p}d", f"{p}phi"
        params.extend(
            [
                (pa, float(tm["a"])),
                (pw, float(tm["w"])),
                (pd, float(tm["d"])),
                (pphi, float(tm["phi"])),
            ]
        )
        return f"({pa} * sin({pw} * ln({time_expr} + {pd}) + {pphi}))"

    if kind == "mul_osc":
        pa = f"{p}a"
        params.append((pa, float(tm["a"])))
        ev = tm["env"]
        if ev == "exp":
            pl = f"{p}lam"
            params.append((pl, float(tm["env_lam"])))
            env_expr = f"exp(-{pl} * {time_expr})"
        elif ev == "pow":
            pd, pr = f"{p}ed", f"{p}er"
            params.extend([(pd, float(tm["env_d"])), (pr, float(tm["env_r"]))])
            env_expr = f"({time_expr} + {pd})^(-{pr})"
        elif ev == "logistic":
            pk, pc = f"{p}ek", f"{p}ec"
            params.extend([(pk, float(tm["env_k"])), (pc, float(tm["env_c"]))])
            env_expr = f"(1 / (1 + exp(-{pk} * ({time_expr} - {pc}))))"
        else:
            pc, pw = f"{p}ec", f"{p}ew"
            params.extend([(pc, float(tm["env_c"])), (pw, float(tm["env_w"]))])
            env_expr = f"exp(-0.5 * (({time_expr} - {pc}) / {pw})^2)"

        if tm["wave"] == "wave":
            pw_f, pphi = f"{p}w", f"{p}phi"
            params.extend([(pw_f, float(tm["wave_w"])), (pphi, float(tm["wave_phi"]))])
            wave_expr = f"sin({pw_f} * {time_expr} + {pphi})"
        else:
            pw_f, pd_w, pphi = f"{p}w", f"{p}wd", f"{p}phi"
            params.extend(
                [
                    (pw_f, float(tm["wave_w"])),
                    (pd_w, float(tm["wave_d"])),
                    (pphi, float(tm["wave_phi"])),
                ]
            )
            wave_expr = f"sin({pw_f} * ln({time_expr} + {pd_w}) + {pphi})"
        return f"({pa} * {env_expr} * {wave_expr})"

    raise ValueError(f"Unsupported term kind for Antimony export: {kind!r}")


def _regime_closed_form(
    reg_params: dict[str, Any],
    time_expr: str,
    prefix: str,
    params: list[tuple[str, float]],
) -> str:
    k0_name = f"{prefix}k0"
    params.append((k0_name, float(reg_params["k0"])))
    parts = [k0_name]
    for idx, tm in enumerate(reg_params["terms"]):
        parts.append(_term_antimony_expr(tm, time_expr, prefix, idx + 1, params))
    return " + ".join(parts)


def _try_autonomous_ode_lines(
    tokens: tuple[int, ...],
    p: dict[str, Any],
) -> list[str] | None:
    """Emit exact autonomous ODE rate rules for 1D/2D/3D autonomous AST families."""
    k0 = float(p["k0"])
    terms = p["terms"]

    if tokens == (OP_ATOM, LINE):
        a = float(terms[0]["a"])
        return [
            "  // 1D autonomous rate rule",
            "  y' = k1",
            "",
            f"  y = {_f(k0)}",
            f"  k1 = {_f(a)}",
        ]

    if tokens == (OP_ATOM, EXP):
        a, k = float(terms[0]["a"]), float(terms[0]["k"])
        return [
            "  // 1D autonomous first-order exponential ODE",
            "  y' = k_rate * (y - k0)",
            "",
            f"  y = {_f(k0 + a)}",
            f"  k0 = {_f(k0)}",
            f"  k_rate = {_f(k)}",
        ]

    if tokens == (OP_ATOM, LOGISTIC):
        a = float(terms[0]["a"])
        k = float(terms[0]["k"])
        c = float(terms[0]["c"])
        if abs(a) <= 1e-12:
            return None
        z0 = max(min(k * c, 60.0), -60.0)
        y0 = k0 + a / (1.0 + math.exp(z0))
        return [
            "  // 1D autonomous logistic ODE",
            "  y' = k_rate * (y - k0) * (1 - (y - k0) / K_amp)",
            "",
            f"  y = {_f(y0)}",
            f"  k0 = {_f(k0)}",
            f"  k_rate = {_f(k)}",
            f"  K_amp = {_f(a)}",
        ]

    if tokens == (OP_ADD2, LINE, EXP):
        slope = float(terms[0]["a"])
        a_e, r_e = float(terms[1]["a"]), float(terms[1]["k"])
        return [
            "  // 2D autonomous linear + exponential ODE system",
            "  x1' = r1 * x1",
            "  y' = slope + r1 * x1",
            "",
            f"  x1 = {_f(a_e)}",
            f"  y = {_f(k0 + a_e)}",
            f"  slope = {_f(slope)}",
            f"  r1 = {_f(r_e)}",
        ]

    if tokens == (OP_ADD2, EXP, EXP):
        a1, r1 = float(terms[0]["a"]), float(terms[0]["k"])
        a2, r2 = float(terms[1]["a"]), float(terms[1]["k"])
        return [
            "  // 2D autonomous bi-exponential (two-compartment) ODE system",
            "  x1' = r1 * x1",
            "  x2' = r2 * x2",
            "  y := k0 + x1 + x2",
            "",
            f"  x1 = {_f(a1)}",
            f"  x2 = {_f(a2)}",
            f"  k0 = {_f(k0)}",
            f"  r1 = {_f(r1)}",
            f"  r2 = {_f(r2)}",
        ]

    if tokens == (OP_ADD3, EXP, EXP, EXP):
        a1, r1 = float(terms[0]["a"]), float(terms[0]["k"])
        a2, r2 = float(terms[1]["a"]), float(terms[1]["k"])
        a3, r3 = float(terms[2]["a"]), float(terms[2]["k"])
        return [
            "  // 3D autonomous tri-exponential (three-compartment) ODE system",
            "  x1' = r1 * x1",
            "  x2' = r2 * x2",
            "  x3' = r3 * x3",
            "  y := k0 + x1 + x2 + x3",
            "",
            f"  x1 = {_f(a1)}",
            f"  x2 = {_f(a2)}",
            f"  x3 = {_f(a3)}",
            f"  k0 = {_f(k0)}",
            f"  r1 = {_f(r1)}",
            f"  r2 = {_f(r2)}",
            f"  r3 = {_f(r3)}",
        ]

    if tokens == (OP_ATOM, WAVE):
        amp = float(terms[0]["a"])
        w = float(terms[0]["w"])
        phi = float(terms[0]["phi"])
        return [
            "  // 2D autonomous harmonic oscillator ODE",
            "  x1' = omega * x2",
            "  x2' = -omega * x1",
            "  y := k0 + x1",
            "",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  k0 = {_f(k0)}",
            f"  omega = {_f(w)}",
        ]

    if tokens == (OP_MUL_OSC, ENV_EXP, WAVE):
        amp = float(terms[0]["a"])
        lam = float(terms[0]["env_lam"])
        w = float(terms[0]["wave_w"])
        phi = float(terms[0]["wave_phi"])
        return [
            "  // 2D autonomous damped harmonic oscillator ODE",
            "  x1' = -lam * x1 + omega * x2",
            "  x2' = -omega * x1 - lam * x2",
            "  y := k0 + x1",
            "",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  k0 = {_f(k0)}",
            f"  lam = {_f(lam)}",
            f"  omega = {_f(w)}",
        ]

    if tokens == (OP_ADD2, LINE, WAVE):
        slope = float(terms[0]["a"])
        amp = float(terms[1]["a"])
        w = float(terms[1]["w"])
        phi = float(terms[1]["phi"])
        return [
            "  // 3D autonomous linear drift + harmonic oscillator ODE",
            "  x0' = slope",
            "  x1' = omega * x2",
            "  x2' = -omega * x1",
            "  y := x0 + x1",
            "",
            f"  x0 = {_f(k0)}",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  slope = {_f(slope)}",
            f"  omega = {_f(w)}",
        ]

    if tokens == (OP_ADD2, EXP, WAVE):
        a_e, r_e = float(terms[0]["a"]), float(terms[0]["k"])
        amp = float(terms[1]["a"])
        w = float(terms[1]["w"])
        phi = float(terms[1]["phi"])
        return [
            "  // 3D autonomous exponential + harmonic oscillator ODE",
            "  x0' = r0 * x0",
            "  x1' = omega * x2",
            "  x2' = -omega * x1",
            "  y := k0 + x0 + x1",
            "",
            f"  x0 = {_f(a_e)}",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  k0 = {_f(k0)}",
            f"  r0 = {_f(r_e)}",
            f"  omega = {_f(w)}",
        ]

    if tokens == (OP_ADD_OSC, LINE, ENV_EXP, WAVE):
        slope = float(terms[0]["a"])
        amp = float(terms[1]["a"])
        lam = float(terms[1]["env_lam"])
        w = float(terms[1]["wave_w"])
        phi = float(terms[1]["wave_phi"])
        return [
            "  // 3D autonomous linear drift + damped oscillator ODE",
            "  x0' = slope",
            "  x1' = -lam * x1 + omega * x2",
            "  x2' = -omega * x1 - lam * x2",
            "  y := x0 + x1",
            "",
            f"  x0 = {_f(k0)}",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  slope = {_f(slope)}",
            f"  lam = {_f(lam)}",
            f"  omega = {_f(w)}",
        ]

    if tokens == (OP_ADD_OSC, EXP, ENV_EXP, WAVE):
        a_e, r_e = float(terms[0]["a"]), float(terms[0]["k"])
        amp = float(terms[1]["a"])
        lam = float(terms[1]["env_lam"])
        w = float(terms[1]["wave_w"])
        phi = float(terms[1]["wave_phi"])
        return [
            "  // 3D autonomous exponential + damped oscillator ODE",
            "  x0' = r0 * x0",
            "  x1' = -lam * x1 + omega * x2",
            "  x2' = -omega * x1 - lam * x2",
            "  y := k0 + x0 + x1",
            "",
            f"  x0 = {_f(a_e)}",
            f"  x1 = {_f(amp * math.sin(phi))}",
            f"  x2 = {_f(amp * math.cos(phi))}",
            f"  k0 = {_f(k0)}",
            f"  r0 = {_f(r_e)}",
            f"  lam = {_f(lam)}",
            f"  omega = {_f(w)}",
        ]

    return None


def export_antimony(gauge: GaugeSlice, best: ScoredCandidate) -> str:
    """Export the top Stage II verified candidate to valid Antimony (``.ant``) syntax."""
    fit = best.fit
    model_id = _safe_model_id(gauge.name)
    lines: list[str] = [
        f"// Retrofit Helium verified model for '{gauge.name}'",
        f"// Stage I symbolic tree: {fit.tree}",
        f"// Stage I skeleton:      {fit.skeleton}",
        f"// Stage I ODE skeleton:  {fit.ode_skeleton or 'none'}",
        f"// Stage I autonomy:      {fit.autonomy}",
        f"// Stage II raw NRMSE:    {best.raw_nrmse:.5f}  (AICc={best.aicc:.2f})",
        f"model {model_id}",
    ]

    if len(fit.tokens_per_regime) > 1 and fit.kink_taus:
        # Switched C^0 piecewise model using Antimony piecewise(...)
        regimes_p: list[dict[str, Any]] = fit.params_dict["regimes"]
        kink_times: list[float] = fit.params_dict["kink_times"]
        params: list[tuple[str, float]] = []
        reg_exprs: list[str] = []

        for r_idx, rp in enumerate(regimes_p):
            if r_idx == 0:
                t_expr = "time"
            else:
                sw_name = f"tswitch_{r_idx}"
                t_expr = f"(time - {sw_name})"
            expr = _regime_closed_form(rp, t_expr, f"r{r_idx + 1}_", params)
            reg_exprs.append(expr)

        pw_args: list[str] = []
        for r_idx, expr in enumerate(reg_exprs[:-1]):
            sw_name = f"tswitch_{r_idx + 1}"
            pw_args.append(f"{expr}, time < {sw_name}")
        pw_args.append(reg_exprs[-1])

        lines.append("  // Switched C^0 piecewise assignment rule (⧺)")
        lines.append(f"  y := piecewise({', '.join(pw_args)})")
        lines.append("")
        for r_idx, t_sw in enumerate(kink_times):
            lines.append(f"  tswitch_{r_idx + 1} = {_f(t_sw)}")
        for pname, pval in params:
            lines.append(f"  {pname} = {_f(pval)}")
    else:
        tokens = fit.tokens_per_regime[0]
        ode_lines = _try_autonomous_ode_lines(tokens, fit.params_dict)
        if ode_lines is not None:
            lines.extend(ode_lines)
        else:
            params = []
            expr = _regime_closed_form(fit.params_dict, "time", "", params)
            lines.append(f"  // Explicit closed-form assignment rule ({fit.autonomy})")
            lines.append(f"  y := {expr}")
            lines.append("")
            for pname, pval in params:
                lines.append(f"  {pname} = {_f(pval)}")

    lines.append("end")
    lines.append("")
    return "\n".join(lines)
