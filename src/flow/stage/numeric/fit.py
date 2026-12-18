"""Stage II raw-dot variable-projection (VarPro) nonlinear fitter for all G_norm ASTs.

ANTI-LEAKAGE GUARANTEE:
Fits exclusively against untouched raw measured observations ``(gauge.t_raw, gauge.y_raw)``
(plus an optional ``(0, 0)`` anchor residual when ``gauge.origin_anchored`` and
``gauge.origin_prepended`` hold). Never touches ``AnalogObject.f`` mesh points.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from lib.gauge import GaugeSlice
from lib.grammar import (
    ENV_EXP,
    ENV_GAUSS,
    ENV_LOGISTIC,
    ENV_POW,
    EXP,
    GAMMA,
    GAUSS,
    HILL,
    LINE,
    LOG,
    LOGISTIC,
    LOGNORM,
    LOGWAVE,
    OP_ADD2,
    OP_ADD3,
    OP_ADD_OSC,
    OP_ATOM,
    OP_MUL_OSC,
    POW,
    WAVE,
    ASTSpec,
    canonicalize_tokens,
    combine_regimes,
    describe_ast,
)

_VARPRO_RCOND: float = 1e-10
_ANCHOR_WEIGHT: float = 1.0
_CONTINUITY_WEIGHT: float = 2.0


@dataclass
class FitResult:
    """Stage II numerical fit result evaluated strictly on raw observations."""

    tokens_per_regime: tuple[tuple[int, ...], ...]
    kink_taus: tuple[float, ...]
    tree: str
    skeleton: str
    ode_skeleton: str | None
    autonomy: str
    params_dict: dict[str, Any]
    fitted_equation: str
    eval_fn: Callable[[np.ndarray], np.ndarray]
    raw_sse: float
    raw_rmse: float
    raw_nrmse: float
    n_params: int
    success: bool


# ---------------------------------------------------------------------------
# Per-term nonlinear parameter bounds and VarPro basis columns on u in [0, 1]
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TermLayout:
    kind: str  # "atom" or "mul_osc"
    atom: int | None
    env: int | None
    wave: int | None
    theta_slice: slice
    n_lin_cols: int


def _atom_bounds(atom: int) -> tuple[list[float], list[float], list[float]]:
    """Return ``(lb, ub, default)`` for one atom's nonlinear parameters on ``u in [0, 1]``."""
    if atom == LINE:
        return [], [], []
    if atom == LOG:
        return [1e-3], [5.0], [0.1]
    if atom == EXP:
        return [-80.0], [16.0], [-2.5]
    if atom == LOGISTIC:
        return [0.5, -0.3], [35.0, 1.3], [8.0, 0.5]
    if atom == HILL:
        return [0.3, 0.02], [10.0, 3.0], [2.0, 0.4]
    if atom == POW:
        return [1e-3, -5.0], [5.0, 5.0], [0.05, 0.5]
    if atom == GAUSS:
        return [-0.3, 0.03], [1.3, 2.0], [0.5, 0.2]
    if atom == LOGNORM:
        return [1e-3, -6.0, 0.08], [2.0, 2.0, 3.0], [0.05, -1.0, 0.6]
    if atom == GAMMA:
        return [0.15, 0.1], [8.0, 80.0], [1.5, 5.0]
    if atom == WAVE:
        return [1.0], [35.0], [8.0]
    if atom == LOGWAVE:
        return [0.5, 1e-3], [25.0, 2.0], [6.0, 0.05]
    raise ValueError(f"Unknown atom token: {atom}")


def _env_bounds(env: int) -> tuple[list[float], list[float], list[float]]:
    if env == ENV_EXP:
        return [0.05], [60.0], [2.0]
    if env == ENV_POW:
        return [1e-3, 0.1], [2.0, 5.0], [0.1, 1.0]
    if env == ENV_LOGISTIC:
        return [-30.0, -0.2], [30.0, 1.2], [8.0, 0.5]
    if env == ENV_GAUSS:
        return [-0.2, 0.05], [1.2, 2.0], [0.5, 0.25]
    raise ValueError(f"Unknown envelope token: {env}")


def _build_layout(
    body: tuple[int, ...],
) -> tuple[list[_TermLayout], np.ndarray, np.ndarray, np.ndarray]:
    """Build parameter slices, bounds, and defaults for any canonical ``G_norm`` body."""
    op = body[0]
    layouts: list[_TermLayout] = []
    lb: list[float] = []
    ub: list[float] = []
    x0: list[float] = []

    def add_atom(atom: int) -> None:
        a_lb, a_ub, a_x0 = _atom_bounds(atom)
        start = len(lb)
        lb.extend(a_lb)
        ub.extend(a_ub)
        x0.extend(a_x0)
        n_cols = 2 if atom in (WAVE, LOGWAVE) else 1
        layouts.append(_TermLayout("atom", atom, None, None, slice(start, len(lb)), n_cols))

    def add_mul_osc(env: int, wave: int) -> None:
        e_lb, e_ub, e_x0 = _env_bounds(env)
        w_lb, w_ub, w_x0 = _atom_bounds(wave)
        start = len(lb)
        lb.extend(e_lb)
        lb.extend(w_lb)
        ub.extend(e_ub)
        ub.extend(w_ub)
        x0.extend(e_x0)
        x0.extend(w_x0)
        layouts.append(_TermLayout("mul_osc", None, env, wave, slice(start, len(lb)), 2))

    if op == OP_ATOM:
        add_atom(body[1])
    elif op in (OP_ADD2, OP_ADD3):
        for atom in body[1:]:
            add_atom(atom)
    elif op == OP_MUL_OSC:
        add_mul_osc(body[1], body[2])
    elif op == OP_ADD_OSC:
        add_atom(body[1])
        add_mul_osc(body[2], body[3])
    else:
        raise ValueError(f"Unsupported combinator: {op}")

    return (
        layouts,
        np.asarray(lb, dtype=np.float64),
        np.asarray(ub, dtype=np.float64),
        np.asarray(x0, dtype=np.float64),
    )


def _eval_env_norm(env: int, u: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """Evaluate normalized envelope on ``u in [0, 1]`` and return ``(values, scale)``."""
    if env == ENV_EXP:
        lam = float(p[0])
        return np.exp(-np.clip(lam * u, -60.0, 60.0)), 1.0
    if env == ENV_POW:
        d, r = float(p[0]), float(p[1])
        raw = np.power(np.maximum(u + d, 1e-9), -r)
        scale = max(float(np.max(np.abs(raw))), 1e-12)
        return raw / scale, scale
    if env == ENV_LOGISTIC:
        k, c = float(p[0]), float(p[1])
        z = np.clip(-k * (u - c), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(z)), 1.0
    if env == ENV_GAUSS:
        c, w = float(p[0]), float(p[1])
        return np.exp(-0.5 * ((u - c) / w) ** 2), 1.0
    raise ValueError(f"Unknown envelope token: {env}")


def _eval_atom_cols(atom: int, u: np.ndarray, p: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Evaluate normalized basis column(s) for one atom and return ``(cols, scale)``."""
    if atom == LINE:
        return [u], 1.0
    if atom == LOG:
        d = float(p[0])
        return [np.log(np.maximum(u + d, 1e-9))], 1.0
    if atom == EXP:
        k = float(p[0])
        if k > 0.0:
            col = np.exp(np.clip(k * (u - 1.0), -60.0, 60.0))
            return [col], float(math.exp(k))
        return [np.exp(np.clip(k * u, -60.0, 60.0))], 1.0
    if atom == LOGISTIC:
        k, c = float(p[0]), float(p[1])
        z = np.clip(-k * (u - c), -60.0, 60.0)
        return [1.0 / (1.0 + np.exp(z))], 1.0
    if atom == HILL:
        n_exp, k_half = float(p[0]), float(p[1])
        u_pos = np.maximum(u, 0.0)
        un = np.power(u_pos, n_exp)
        kn = k_half**n_exp
        return [un / np.maximum(kn + un, 1e-30)], 1.0
    if atom == POW:
        d, r = float(p[0]), float(p[1])
        raw = np.power(np.maximum(u + d, 1e-9), r)
        scale = max(float(np.max(np.abs(raw))), 1e-12)
        return [raw / scale], scale
    if atom == GAUSS:
        c, w = float(p[0]), float(p[1])
        return [np.exp(-0.5 * ((u - c) / w) ** 2)], 1.0
    if atom == LOGNORM:
        d, mu, w = float(p[0]), float(p[1]), float(p[2])
        return [np.exp(-0.5 * ((np.log(np.maximum(u + d, 1e-9)) - mu) / w) ** 2)], 1.0
    if atom == GAMMA:
        r, k = float(p[0]), float(p[1])
        u_pos = np.maximum(u, 0.0)
        u_pk = min(r / k, 1.0)
        peak = max((u_pk**r) * math.exp(-k * u_pk), 1e-12)
        raw = np.power(u_pos, r) * np.exp(-np.clip(k * u_pos, 0.0, 60.0))
        return [raw / peak], peak
    if atom == WAVE:
        omega = float(p[0])
        ang = omega * u
        return [np.sin(ang), np.cos(ang)], 1.0
    if atom == LOGWAVE:
        omega, d = float(p[0]), float(p[1])
        ang = omega * np.log(np.maximum(u + d, 1e-9))
        return [np.sin(ang), np.cos(ang)], 1.0
    raise ValueError(f"Unknown atom token: {atom}")


def _design_matrix(
    layouts: list[_TermLayout],
    u: np.ndarray,
    theta: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Build VarPro linear design matrix ``[1, phi_1, ...]`` and per-term column scales."""
    cols: list[np.ndarray] = [np.ones_like(u, dtype=np.float64)]
    scales: list[float] = []
    for lay in layouts:
        p = theta[lay.theta_slice]
        if lay.kind == "atom":
            assert lay.atom is not None
            t_cols, sc = _eval_atom_cols(lay.atom, u, p)
            cols.extend(t_cols)
            scales.append(sc)
        else:
            assert lay.env is not None and lay.wave is not None
            n_env = len(_env_bounds(lay.env)[0])
            env_vals, env_sc = _eval_env_norm(lay.env, u, p[:n_env])
            w_cols, _ = _eval_atom_cols(lay.wave, u, p[n_env:])
            cols.append(env_vals * w_cols[0])
            cols.append(env_vals * w_cols[1])
            scales.append(env_sc)
    return np.column_stack(cols), scales


def _solve_varpro(
    layouts: list[_TermLayout],
    u_opt: np.ndarray,
    y_opt: np.ndarray,
    w_sqrt: np.ndarray,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Solve linear weights analytically for fixed nonlinear ``theta`` with gentle ridge."""
    x_mat, scales = _design_matrix(layouts, u_opt, theta)
    xw = x_mat * w_sqrt[:, None]
    yw = y_opt * w_sqrt
    n_cols = xw.shape[1]
    if n_cols > 1:
        # Tiny ridge on non-intercept columns prevents 1e7 collinear cancellations.
        reg = np.zeros((n_cols - 1, n_cols), dtype=np.float64)
        reg[np.arange(n_cols - 1), np.arange(1, n_cols)] = 1e-4
        x_aug = np.vstack((xw, reg))
        y_aug = np.concatenate((yw, np.zeros(n_cols - 1, dtype=np.float64)))
        coef, *_ = np.linalg.lstsq(x_aug, y_aug, rcond=_VARPRO_RCOND)
    else:
        coef, *_ = np.linalg.lstsq(xw, yw, rcond=_VARPRO_RCOND)
    res_w = xw @ coef - yw
    return coef, res_w, scales


def _generate_probes(
    body: tuple[int, ...],
    layouts: list[_TermLayout],
    lb: np.ndarray,
    ub: np.ndarray,
    x0: np.ndarray,
) -> list[np.ndarray]:
    """Generate deterministic domain-informed + Latin-hypercube initial probes."""
    n_nl = lb.size
    if n_nl == 0:
        return [np.empty(0, dtype=np.float64)]

    seed = sum((idx + 1) * (tok + 7) for idx, tok in enumerate(body))
    rng = np.random.default_rng(seed)

    probes: list[np.ndarray] = [x0.copy()]

    # Targeted 1D/2D sweeps for hard oscillatory and bi-exponential landscapes
    if body == (OP_ATOM, EXP):
        for k in (-50.0, -20.0, -10.0, -5.0, -2.0, -0.5, 0.5, 2.0, 5.0, 10.0):
            probes.append(np.array([k], dtype=np.float64))
    elif body == (OP_ADD2, EXP, EXP):
        for k1, k2 in (
            (-60.0, -4.0),
            (-40.0, -3.5),
            (-25.0, -3.0),
            (-15.0, -2.0),
            (-8.0, -1.0),
            (-4.0, -0.5),
            (-12.0, -3.0),
            (-5.0, 2.0),
            (-10.0, 4.0),
        ):
            probes.append(np.array([k1, k2], dtype=np.float64))
    elif body == (OP_ATOM, WAVE):
        for w in np.linspace(2.0, 32.0, 24):
            probes.append(np.array([w], dtype=np.float64))
    elif body == (OP_MUL_OSC, ENV_EXP, WAVE):
        for lam in (0.5, 2.0, 5.0):
            for w in np.linspace(2.5, 28.0, 12):
                probes.append(np.array([lam, w], dtype=np.float64))
    elif body == (OP_ADD2, LINE, WAVE):
        for w in np.linspace(2.0, 30.0, 20):
            probes.append(np.array([w], dtype=np.float64))
    elif body == (OP_ATOM, LOGISTIC):
        for c in (0.15, 0.35, 0.5, 0.65, 0.85):
            for k in (4.0, 10.0, 22.0):
                probes.append(np.array([k, c], dtype=np.float64))
    elif body == (OP_ATOM, GAMMA):
        for r, k in ((0.5, 2.0), (1.0, 4.0), (1.5, 6.0), (2.0, 8.0), (3.0, 10.0), (1.2, 2.5)):
            probes.append(np.array([r, k], dtype=np.float64))

    # Stratified Latin-hypercube draws across all dimensions
    n_lhs = 28 if n_nl <= 3 else 40
    u_lhs = np.zeros((n_lhs, n_nl), dtype=np.float64)
    for d in range(n_nl):
        perm = rng.permutation(n_lhs)
        u_lhs[:, d] = (perm + rng.uniform(0.1, 0.9, size=n_lhs)) / n_lhs

    for row in u_lhs:
        # Use log-spaced sampling for positive-only scale/rate parameters where wide
        vec = lb + row * (ub - lb)
        for j in range(n_nl):
            if lb[j] > 0.0 and ub[j] / lb[j] >= 50.0:
                vec[j] = math.exp(math.log(lb[j]) + row[j] * (math.log(ub[j]) - math.log(lb[j])))
        probes.append(np.clip(vec, lb + 1e-9, ub - 1e-9))

    return [np.clip(p, lb, ub) for p in probes]


def _select_diverse_starts(
    ranked_probes: list[tuple[float, np.ndarray]],
    lb: np.ndarray,
    ub: np.ndarray,
    n_starts: int = 4,
) -> list[np.ndarray]:
    """Select top diverse initial points in normalized box coordinates."""
    span = np.maximum(ub - lb, 1e-6)
    chosen: list[np.ndarray] = []
    for _, pt in ranked_probes:
        if len(chosen) >= n_starts:
            break
        pt_u = (pt - lb) / span
        if all(float(np.linalg.norm(pt_u - (c - lb) / span)) > 0.12 for c in chosen):
            chosen.append(pt)
    if len(chosen) < n_starts:
        for _, pt in ranked_probes:
            if len(chosen) >= n_starts:
                break
            if not any(np.allclose(pt, c) for c in chosen):
                chosen.append(pt)
    return chosen


# ---------------------------------------------------------------------------
# Physical parameter extraction, equation formatting, and callable builder
# ---------------------------------------------------------------------------


def _fmt_num(val: float) -> str:
    return f"{val:.4g}"


def _convert_to_physical(
    body: tuple[int, ...],
    layouts: list[_TermLayout],
    coef: np.ndarray,
    theta: np.ndarray,
    scales: list[float],
    t_lo: float,
    span: float,
    y_scale: float,
) -> tuple[dict[str, Any], str, Callable[[np.ndarray], np.ndarray]]:
    """Convert fitted normalized VarPro parameters to exact physical coordinates."""
    k0 = float(coef[0]) * y_scale
    params_flat: dict[str, float] = {}
    terms_meta: list[dict[str, Any]] = []
    eq_parts: list[str] = []

    var_name = "t" if abs(t_lo) <= 1e-12 else f"(t - {_fmt_num(t_lo)})"
    col_idx = 1
    next_k = 1
    ln_span = math.log(span)

    for lay, sc in zip(layouts, scales, strict=True):
        p = theta[lay.theta_slice]
        if lay.kind == "atom":
            assert lay.atom is not None
            atom = lay.atom
            if atom == LINE:
                a_phys = float(coef[col_idx]) * y_scale / span
                col_idx += 1
                params_flat[f"k{next_k}"] = a_phys
                next_k += 1
                terms_meta.append({"kind": "line", "a": a_phys})
                eq_parts.append(f"{_fmt_num(a_phys)}*{var_name}")

            elif atom == LOG:
                a_phys = float(coef[col_idx]) * y_scale
                col_idx += 1
                d_phys = float(p[0]) * span
                k0 -= a_phys * ln_span
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = d_phys
                next_k += 2
                terms_meta.append({"kind": "log", "a": a_phys, "d": d_phys})
                eq_parts.append(f"{_fmt_num(a_phys)}*ln({var_name} + {_fmt_num(d_phys)})")

            elif atom == EXP:
                c_val = float(coef[col_idx])
                col_idx += 1
                k_norm = float(p[0])
                a_phys = (c_val / sc) * y_scale
                k_phys = k_norm / span
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = k_phys
                next_k += 2
                terms_meta.append({"kind": "exp", "a": a_phys, "k": k_phys})
                eq_parts.append(f"{_fmt_num(a_phys)}*exp({_fmt_num(k_phys)}*{var_name})")

            elif atom == LOGISTIC:
                a_phys = float(coef[col_idx]) * y_scale
                col_idx += 1
                k_phys = float(p[0]) / span
                c_phys = float(p[1]) * span
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = k_phys
                params_flat[f"k{next_k + 2}"] = c_phys
                next_k += 3
                terms_meta.append({"kind": "logistic", "a": a_phys, "k": k_phys, "c": c_phys})
                eq_parts.append(
                    f"{_fmt_num(a_phys)}/(1 + exp(-{_fmt_num(k_phys)}*"
                    f"({var_name} - {_fmt_num(c_phys)})))"
                )

            elif atom == HILL:
                a_phys = float(coef[col_idx]) * y_scale
                col_idx += 1
                n_phys = float(p[0])
                k_half = float(p[1]) * span
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = n_phys
                params_flat[f"k{next_k + 2}"] = k_half
                next_k += 3
                terms_meta.append({"kind": "hill", "a": a_phys, "n": n_phys, "K": k_half})
                eq_parts.append(
                    f"{_fmt_num(a_phys)}*{var_name}^{_fmt_num(n_phys)}/"
                    f"({_fmt_num(k_half)}^{_fmt_num(n_phys)} + {var_name}^{_fmt_num(n_phys)})"
                )

            elif atom == POW:
                c_val = float(coef[col_idx])
                col_idx += 1
                d_phys = float(p[0]) * span
                r_phys = float(p[1])
                a_phys = (c_val / sc) * y_scale * (span ** (-r_phys))
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = d_phys
                params_flat[f"k{next_k + 2}"] = r_phys
                next_k += 3
                terms_meta.append({"kind": "pow", "a": a_phys, "d": d_phys, "r": r_phys})
                eq_parts.append(
                    f"{_fmt_num(a_phys)}*({var_name} + {_fmt_num(d_phys)})^{_fmt_num(r_phys)}"
                )

            elif atom == GAUSS:
                a_phys = float(coef[col_idx]) * y_scale
                col_idx += 1
                c_phys = float(p[0]) * span
                w_phys = float(p[1]) * span
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = c_phys
                params_flat[f"k{next_k + 2}"] = w_phys
                next_k += 3
                terms_meta.append({"kind": "gauss", "a": a_phys, "c": c_phys, "w": w_phys})
                eq_parts.append(
                    f"{_fmt_num(a_phys)}*exp(-0.5*(({var_name} - {_fmt_num(c_phys)})/"
                    f"{_fmt_num(w_phys)})^2)"
                )

            elif atom == LOGNORM:
                a_phys = float(coef[col_idx]) * y_scale
                col_idx += 1
                d_phys = float(p[0]) * span
                mu_phys = float(p[1]) + ln_span
                w_phys = float(p[2])
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = d_phys
                params_flat[f"k{next_k + 2}"] = mu_phys
                params_flat[f"k{next_k + 3}"] = w_phys
                next_k += 4
                terms_meta.append(
                    {"kind": "lognorm", "a": a_phys, "d": d_phys, "mu": mu_phys, "w": w_phys}
                )
                eq_parts.append(
                    f"{_fmt_num(a_phys)}*exp(-0.5*((ln({var_name} + {_fmt_num(d_phys)}) - "
                    f"{_fmt_num(mu_phys)})/{_fmt_num(w_phys)})^2)"
                )

            elif atom == GAMMA:
                c_val = float(coef[col_idx])
                col_idx += 1
                r_phys = float(p[0])
                k_phys = float(p[1]) / span
                a_phys = (c_val / sc) * y_scale * (span ** (-r_phys))
                params_flat[f"k{next_k}"] = a_phys
                params_flat[f"k{next_k + 1}"] = r_phys
                params_flat[f"k{next_k + 2}"] = k_phys
                next_k += 3
                terms_meta.append({"kind": "gamma", "a": a_phys, "r": r_phys, "k": k_phys})
                eq_parts.append(
                    f"{_fmt_num(a_phys)}*{var_name}^{_fmt_num(r_phys)}*"
                    f"exp(-{_fmt_num(k_phys)}*{var_name})"
                )

            elif atom == WAVE:
                c_sin = float(coef[col_idx])
                c_cos = float(coef[col_idx + 1])
                col_idx += 2
                amp = math.hypot(c_sin, c_cos) * y_scale
                phi = math.atan2(c_cos, c_sin)
                w_phys = float(p[0]) / span
                params_flat[f"k{next_k}"] = amp
                params_flat[f"k{next_k + 1}"] = w_phys
                params_flat[f"k{next_k + 2}"] = phi
                next_k += 3
                terms_meta.append({"kind": "wave", "a": amp, "w": w_phys, "phi": phi})
                eq_parts.append(
                    f"{_fmt_num(amp)}*sin({_fmt_num(w_phys)}*{var_name} + {_fmt_num(phi)})"
                )

            elif atom == LOGWAVE:
                c_sin = float(coef[col_idx])
                c_cos = float(coef[col_idx + 1])
                col_idx += 2
                amp = math.hypot(c_sin, c_cos) * y_scale
                phi_raw = math.atan2(c_cos, c_sin)
                w_phys = float(p[0])
                d_phys = float(p[1]) * span
                phi_phys = ((phi_raw - w_phys * ln_span + math.pi) % (2.0 * math.pi)) - math.pi
                params_flat[f"k{next_k}"] = amp
                params_flat[f"k{next_k + 1}"] = w_phys
                params_flat[f"k{next_k + 2}"] = d_phys
                params_flat[f"k{next_k + 3}"] = phi_phys
                next_k += 4
                terms_meta.append(
                    {"kind": "logwave", "a": amp, "w": w_phys, "d": d_phys, "phi": phi_phys}
                )
                eq_parts.append(
                    f"{_fmt_num(amp)}*sin({_fmt_num(w_phys)}*ln({var_name} + {_fmt_num(d_phys)}) "
                    f"+ {_fmt_num(phi_phys)})"
                )
        else:
            assert lay.env is not None and lay.wave is not None
            c_sin = float(coef[col_idx])
            c_cos = float(coef[col_idx + 1])
            col_idx += 2
            amp_raw = math.hypot(c_sin, c_cos) * y_scale
            phi_raw = math.atan2(c_cos, c_sin)

            n_env = len(_env_bounds(lay.env)[0])
            p_env = p[:n_env]
            p_wave = p[n_env:]

            env_meta: dict[str, Any]
            if lay.env == ENV_EXP:
                lam_phys = float(p_env[0]) / span
                amp = amp_raw
                env_meta = {"env": "exp", "env_lam": lam_phys}
                env_str = f"exp(-{_fmt_num(lam_phys)}*{var_name})"
                env_params = [lam_phys]
            elif lay.env == ENV_POW:
                d_e = float(p_env[0]) * span
                r_e = float(p_env[1])
                amp = (amp_raw / sc) * (span**r_e)
                env_meta = {"env": "pow", "env_d": d_e, "env_r": r_e}
                env_str = f"({var_name} + {_fmt_num(d_e)})^(-{_fmt_num(r_e)})"
                env_params = [d_e, r_e]
            elif lay.env == ENV_LOGISTIC:
                k_e = float(p_env[0]) / span
                c_e = float(p_env[1]) * span
                amp = amp_raw
                env_meta = {"env": "logistic", "env_k": k_e, "env_c": c_e}
                env_str = (
                    f"(1/(1 + exp(-{_fmt_num(k_e)}*({var_name} - {_fmt_num(c_e)}))))"
                )
                env_params = [k_e, c_e]
            else:  # ENV_GAUSS
                c_e = float(p_env[0]) * span
                w_e = float(p_env[1]) * span
                amp = amp_raw
                env_meta = {"env": "gauss", "env_c": c_e, "env_w": w_e}
                env_str = (
                    f"exp(-0.5*(({var_name} - {_fmt_num(c_e)})/{_fmt_num(w_e)})^2)"
                )
                env_params = [c_e, w_e]

            params_flat[f"k{next_k}"] = amp
            next_k += 1
            for ep in env_params:
                params_flat[f"k{next_k}"] = ep
                next_k += 1

            if lay.wave == WAVE:
                w_phys = float(p_wave[0]) / span
                phi_phys = phi_raw
                wave_meta = {"wave": "wave", "wave_w": w_phys, "wave_phi": phi_phys}
                wave_str = f"sin({_fmt_num(w_phys)}*{var_name} + {_fmt_num(phi_phys)})"
                params_flat[f"k{next_k}"] = w_phys
                params_flat[f"k{next_k + 1}"] = phi_phys
                next_k += 2
            else:  # LOGWAVE
                w_phys = float(p_wave[0])
                d_w = float(p_wave[1]) * span
                phi_phys = ((phi_raw - w_phys * ln_span + math.pi) % (2.0 * math.pi)) - math.pi
                wave_meta = {
                    "wave": "logwave",
                    "wave_w": w_phys,
                    "wave_d": d_w,
                    "wave_phi": phi_phys,
                }
                wave_str = (
                    f"sin({_fmt_num(w_phys)}*ln({var_name} + {_fmt_num(d_w)}) "
                    f"+ {_fmt_num(phi_phys)})"
                )
                params_flat[f"k{next_k}"] = w_phys
                params_flat[f"k{next_k + 1}"] = d_w
                params_flat[f"k{next_k + 2}"] = phi_phys
                next_k += 3

            terms_meta.append({"kind": "mul_osc", "a": amp, **env_meta, **wave_meta})
            eq_parts.append(f"{_fmt_num(amp)}*{env_str}*{wave_str}")

    ordered_params: dict[str, Any] = {"k0": k0}
    ordered_params.update(params_flat)
    ordered_params["t_lo"] = t_lo
    ordered_params["span"] = span
    ordered_params["tokens"] = list(body)
    ordered_params["terms"] = terms_meta

    fitted_eq = f"{_fmt_num(k0)} + " + " + ".join(eq_parts)

    def _eval_physical(t_in: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_in, dtype=np.float64)
        s = t_arr - t_lo
        y_out = np.full_like(s, k0, dtype=np.float64)
        for tm in terms_meta:
            kind = tm["kind"]
            if kind == "line":
                y_out = y_out + tm["a"] * s
            elif kind == "log":
                y_out = y_out + tm["a"] * np.log(np.maximum(s + tm["d"], 1e-12))
            elif kind == "exp":
                y_out = y_out + tm["a"] * np.exp(np.clip(tm["k"] * s, -60.0, 60.0))
            elif kind == "logistic":
                z = np.clip(-tm["k"] * (s - tm["c"]), -60.0, 60.0)
                y_out = y_out + tm["a"] / (1.0 + np.exp(z))
            elif kind == "hill":
                s_pos = np.maximum(s, 0.0)
                sn = np.power(s_pos, tm["n"])
                kn = tm["K"] ** tm["n"]
                y_out = y_out + tm["a"] * sn / np.maximum(kn + sn, 1e-30)
            elif kind == "pow":
                y_out = y_out + tm["a"] * np.power(np.maximum(s + tm["d"], 1e-12), tm["r"])
            elif kind == "gauss":
                y_out = y_out + tm["a"] * np.exp(-0.5 * ((s - tm["c"]) / tm["w"]) ** 2)
            elif kind == "lognorm":
                lv = np.log(np.maximum(s + tm["d"], 1e-12))
                y_out = y_out + tm["a"] * np.exp(-0.5 * ((lv - tm["mu"]) / tm["w"]) ** 2)
            elif kind == "gamma":
                s_pos = np.maximum(s, 0.0)
                y_out = y_out + tm["a"] * np.power(s_pos, tm["r"]) * np.exp(
                    -np.clip(tm["k"] * s_pos, -60.0, 60.0)
                )
            elif kind == "wave":
                y_out = y_out + tm["a"] * np.sin(tm["w"] * s + tm["phi"])
            elif kind == "logwave":
                lv = np.log(np.maximum(s + tm["d"], 1e-12))
                y_out = y_out + tm["a"] * np.sin(tm["w"] * lv + tm["phi"])
            elif kind == "mul_osc":
                ev_kind = tm["env"]
                if ev_kind == "exp":
                    ev = np.exp(-np.clip(tm["env_lam"] * s, -60.0, 60.0))
                elif ev_kind == "pow":
                    ev = np.power(np.maximum(s + tm["env_d"], 1e-12), -tm["env_r"])
                elif ev_kind == "logistic":
                    z = np.clip(-tm["env_k"] * (s - tm["env_c"]), -60.0, 60.0)
                    ev = 1.0 / (1.0 + np.exp(z))
                else:
                    ev = np.exp(-0.5 * ((s - tm["env_c"]) / tm["env_w"]) ** 2)

                if tm["wave"] == "wave":
                    wv = np.sin(tm["wave_w"] * s + tm["wave_phi"])
                else:
                    lv = np.log(np.maximum(s + tm["wave_d"], 1e-12))
                    wv = np.sin(tm["wave_w"] * lv + tm["wave_phi"])
                y_out = y_out + tm["a"] * ev * wv
        return y_out

    return ordered_params, fitted_eq, _eval_physical


def _fit_single_regime_raw(
    tokens: Sequence[int],
    t_seg_raw: np.ndarray,
    y_seg_raw: np.ndarray,
    *,
    t_lo: float,
    t_hi: float,
    y_scale: float,
    anchor_point: tuple[float, float, float] | None = None,
) -> tuple[ASTSpec, dict[str, Any], str, Callable[[np.ndarray], np.ndarray], bool]:
    """Fit one canonical ``G_norm`` AST on raw points inside ``[t_lo, t_hi]``."""
    body = canonicalize_tokens(tokens)
    spec = describe_ast(body)
    span = max(float(t_hi - t_lo), 1e-12)
    y_sc = max(float(y_scale), 1e-12)

    u_raw = np.clip((t_seg_raw - t_lo) / span, 0.0, 1.0)
    yn_raw = y_seg_raw / y_sc

    if anchor_point is not None:
        t_anc, y_anc, w_anc = anchor_point
        u_anc = float(np.clip((t_anc - t_lo) / span, 0.0, 1.0))
        yn_anc = float(y_anc) / y_sc
        u_opt = np.concatenate((np.array([u_anc], dtype=np.float64), u_raw))
        y_opt = np.concatenate((np.array([yn_anc], dtype=np.float64), yn_raw))
        w_sqrt = np.concatenate(
            (np.array([math.sqrt(w_anc)], dtype=np.float64), np.ones_like(u_raw))
        )
    else:
        u_opt = u_raw
        y_opt = yn_raw
        w_sqrt = np.ones_like(u_raw)

    layouts, lb, ub, x0 = _build_layout(body)

    if lb.size == 0:
        # Purely linear AST (e.g. LINE): exact single-shot OLS
        empty_theta = np.empty(0, dtype=np.float64)
        coef, _, scales = _solve_varpro(layouts, u_opt, y_opt, w_sqrt, empty_theta)
        params, eq_str, eval_fn = _convert_to_physical(
            body, layouts, coef, empty_theta, scales, t_lo, span, y_sc
        )
        return spec, params, eq_str, eval_fn, True

    probes = _generate_probes(body, layouts, lb, ub, x0)
    probe_scores: list[tuple[float, np.ndarray]] = []
    for pt in probes:
        _, res_w, _ = _solve_varpro(layouts, u_opt, y_opt, w_sqrt, pt)
        cost = float(np.dot(res_w, res_w))
        if math.isfinite(cost):
            probe_scores.append((cost, pt))

    probe_scores.sort(key=lambda item: item[0])
    starts = _select_diverse_starts(probe_scores, lb, ub, n_starts=4)

    best_cost = float("inf")
    best_theta = starts[0] if starts else x0
    best_success = False

    def _residual_fn(th: np.ndarray) -> np.ndarray:
        _, res_w, _ = _solve_varpro(layouts, u_opt, y_opt, w_sqrt, th)
        return res_w

    for st in starts:
        try:
            sol = least_squares(
                _residual_fn,
                st,
                bounds=(lb, ub),
                method="trf",
                max_nfev=120,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            cost = float(np.dot(sol.fun, sol.fun))
            if math.isfinite(cost) and cost < best_cost:
                best_cost = cost
                best_theta = sol.x.copy()
                best_success = bool(sol.success)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue

    if not math.isfinite(best_cost) and probe_scores:
        best_cost, best_theta = probe_scores[0]
        best_success = True

    coef, _, scales = _solve_varpro(layouts, u_opt, y_opt, w_sqrt, best_theta)
    params, eq_str, eval_fn = _convert_to_physical(
        body, layouts, coef, best_theta, scales, t_lo, span, y_sc
    )
    return spec, params, eq_str, eval_fn, best_success


def fit_single_ast(
    gauge: GaugeSlice,
    tokens: Sequence[int],
) -> FitResult:
    """Fit one single-regime canonical AST strictly on ``(gauge.t_raw, gauge.y_raw)``."""
    anchor = (
        (0.0, 0.0, _ANCHOR_WEIGHT)
        if (gauge.origin_anchored and gauge.origin_prepended)
        else None
    )
    spec, params, eq_str, eval_fn, ok = _fit_single_regime_raw(
        tokens,
        gauge.t_raw,
        gauge.y_raw,
        t_lo=0.0,
        t_hi=gauge.t_max,
        y_scale=gauge.y_max,
        anchor_point=anchor,
    )

    y_pred = eval_fn(gauge.t_raw)
    err = y_pred - gauge.y_raw
    raw_sse = float(np.dot(err, err))
    raw_rmse = float(math.sqrt(raw_sse / max(gauge.n_raw, 1)))
    raw_nrmse = raw_rmse / max(gauge.y_max, 1e-12)

    return FitResult(
        tokens_per_regime=(spec.tokens,),
        kink_taus=(),
        tree=spec.tree,
        skeleton=spec.skeleton,
        ode_skeleton=spec.ode_skeleton,
        autonomy=spec.autonomy,
        params_dict=params,
        fitted_equation=eq_str,
        eval_fn=eval_fn,
        raw_sse=raw_sse,
        raw_rmse=raw_rmse,
        raw_nrmse=raw_nrmse,
        n_params=spec.param_count,
        success=ok,
    )


def fit_candidate(
    gauge: GaugeSlice,
    tokens_per_regime: Sequence[Sequence[int]],
    kink_taus: Sequence[float] = (),
) -> FitResult:
    """Fit a single-regime or piecewise ``⧺`` candidate strictly on raw measured dots."""
    tpr = tuple(canonicalize_tokens(seg) for seg in tokens_per_regime)
    kinks = tuple(float(k) for k in kink_taus)

    if len(tpr) == 1 and not kinks:
        return fit_single_ast(gauge, tpr[0])

    if len(kinks) != len(tpr) - 1:
        raise ValueError(
            f"Expected {len(tpr) - 1} kink_taus for {len(tpr)} regimes, got {len(kinks)}."
        )

    t_kinks = tuple(float(gauge.to_t(k)) for k in kinks)
    t_bounds = (0.0, *t_kinks, gauge.t_max)

    regime_specs: list[ASTSpec] = []
    regime_params: list[dict[str, Any]] = []
    regime_eqs: list[str] = []
    regime_evals: list[Callable[[np.ndarray], np.ndarray]] = []
    all_ok = True

    for r_idx, seg_tokens in enumerate(tpr):
        t_lo = float(t_bounds[r_idx])
        t_hi = float(t_bounds[r_idx + 1])
        tol = 1e-9 * max(gauge.t_max, 1.0)
        mask = (gauge.t_raw >= t_lo - tol) & (gauge.t_raw <= t_hi + tol)
        t_sub = gauge.t_raw[mask]
        y_sub = gauge.y_raw[mask]

        # If a regime has < 2 raw dots, borrow nearest raw dots to keep the solve well-posed.
        if t_sub.size < 2:
            mid = 0.5 * (t_lo + t_hi)
            nearest = np.argsort(np.abs(gauge.t_raw - mid))[: min(3, gauge.n_raw)]
            nearest = np.sort(nearest)
            t_sub = gauge.t_raw[nearest]
            y_sub = gauge.y_raw[nearest]

        anchor: tuple[float, float, float] | None = None
        if r_idx == 0 and gauge.origin_anchored and gauge.origin_prepended:
            anchor = (0.0, 0.0, _ANCHOR_WEIGHT)
        elif r_idx > 0:
            # Enforce C^0 continuity at the switch time if not already anchored by a raw dot.
            has_kink_dot = bool(np.any(np.abs(t_sub - t_lo) <= tol))
            if not has_kink_dot:
                prev_val = float(regime_evals[-1](np.array([t_lo], dtype=np.float64))[0])
                anchor = (t_lo, prev_val, _CONTINUITY_WEIGHT)

        spec, params, eq_str, eval_fn, ok = _fit_single_regime_raw(
            seg_tokens,
            t_sub,
            y_sub,
            t_lo=t_lo,
            t_hi=t_hi,
            y_scale=gauge.y_max,
            anchor_point=anchor,
        )
        regime_specs.append(spec)
        regime_params.append(params)
        regime_eqs.append(f"[{_fmt_num(t_lo)}, {_fmt_num(t_hi)}]: {eq_str}")
        regime_evals.append(eval_fn)
        all_ok = all_ok and ok

    merged = combine_regimes(regime_specs, kinks)

    def _eval_piecewise(t_in: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_in, dtype=np.float64)
        out = np.empty_like(t_arr, dtype=np.float64)
        for idx_r, fn in enumerate(regime_evals):
            if idx_r == 0:
                reg_mask = t_arr < t_kinks[0]
            elif idx_r == len(regime_evals) - 1:
                reg_mask = t_arr >= t_kinks[-1]
            else:
                reg_mask = (t_arr >= t_kinks[idx_r - 1]) & (t_arr < t_kinks[idx_r])
            if np.any(reg_mask):
                out[reg_mask] = fn(t_arr[reg_mask])
        return out

    y_pred = _eval_piecewise(gauge.t_raw)
    err = y_pred - gauge.y_raw
    raw_sse = float(np.dot(err, err))
    raw_rmse = float(math.sqrt(raw_sse / max(gauge.n_raw, 1)))
    raw_nrmse = raw_rmse / max(gauge.y_max, 1e-12)

    params_dict: dict[str, Any] = {
        "is_switched": True,
        "kink_taus": list(kinks),
        "kink_times": list(t_kinks),
        "regimes": regime_params,
    }

    return FitResult(
        tokens_per_regime=tpr,
        kink_taus=kinks,
        tree=str(merged["tree"]),
        skeleton=str(merged["skeleton"]),
        ode_skeleton=merged["ode_skeleton"],
        autonomy=str(merged["autonomy"]),
        params_dict=params_dict,
        fitted_equation=" ⧺ ".join(regime_eqs),
        eval_fn=_eval_piecewise,
        raw_sse=raw_sse,
        raw_rmse=raw_rmse,
        raw_nrmse=raw_nrmse,
        n_params=int(merged["param_count"]),
        success=all_ok,
    )
