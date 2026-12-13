"""Stage II Vectorized Multi-Column VarPro Fitter with FFT wave seeding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from krypton.grammar.ast import Leaf, Node
from krypton.grammar.eval_ast import (
    collect_param_specs,
    eval_basis_columns,
    honest_param_count,
    solve_varpro,
)
from krypton.grammar.sampler import draw_param
from krypton.stage1.preprocess.rail import Rail


@dataclass
class FitResult:
    ast: Node
    theta: np.ndarray
    coefs: np.ndarray
    y_dots_hat: np.ndarray  # normalized [0, 1] box predictions at dot times
    y_rail_hat: np.ndarray  # normalized [0, 1] box predictions on dense 256-pt grid
    t_dense: np.ndarray
    dot_rmse: float
    rail_rmse: float
    k_honest: int
    saturated: bool


def _fft_dominant_modes(t_dense: np.ndarray, y_dense: np.ndarray) -> list[tuple[float, float]]:
    """Estimate dominant (omega, phase) pairs via complex FFT on the detrended rail."""
    n = len(t_dense)
    A = np.column_stack([np.ones(n), t_dense])
    c, *_ = np.linalg.lstsq(A, y_dense, rcond=None)
    yd = y_dense - A @ c
    fft_c = np.fft.rfft(yd)
    spec = np.abs(fft_c)
    freqs = np.fft.rfftfreq(n, d=1.0 / (n - 1))  # cycles per unit box
    # Keep frequencies up to rail Nyquist (no arbitrary upper cap!)
    nyq = 0.45 * (n - 1)
    valid = np.where((freqs >= 0.5) & (freqs <= nyq))[0]
    if len(valid) == 0:
        return [(2.0 * np.pi * 2.0, 0.0), (2.0 * np.pi * 4.0, 0.0)]
    order = valid[np.argsort(spec[valid])[::-1]]
    modes: list[tuple[float, float]] = []
    for idx in order:
        w = float(2.0 * np.pi * freqs[idx])
        ph = float(((np.angle(fft_c[idx]) + 0.5 * np.pi + np.pi) % (2 * np.pi)) - np.pi)
        if all(abs(w - prev_w) > 3.0 for prev_w, _ in modes):
            modes.append((w, ph))
        if len(modes) >= 4:
            break
    # Ensure 2nd harmonic of fundamental is always at index 1 (for asymmetric pulse trains!)
    if modes:
        w0, _ = modes[0]
        w2 = 2.0 * w0
        idx2 = int(np.argmin(np.abs(2.0 * np.pi * freqs - w2)))
        ph2 = float(((np.angle(fft_c[idx2]) + 0.5 * np.pi + np.pi) % (2 * np.pi)) - np.pi)
        if len(modes) < 2 or abs(modes[1][0] - w2) > 4.0:
            modes.insert(1, (w2, ph2))
    return modes or [(2.0 * np.pi * 2.0, 0.0)]


def fit_ast(
    ast: Node,
    rail: Rail,
    *,
    n_starts: int = 48,
    top_rail_refine: int = 3,
    top_dot_polish: int = 2,
    hint_knots: list[float] | None = None,
    seed: int = 0,
) -> FitResult:
    """Fit any Krypton AST to exact dots using vectorized VarPro warm-start + rail->dot refinement."""
    rng = np.random.default_rng(seed)
    t_dots = rail.t_dots
    y_dots = rail.y_dots
    t_dense = np.linspace(0.0, 1.0, 256)
    y_rail = rail.spline(t_dense)

    specs = collect_param_specs(ast)
    P = len(specs)

    # Fast path: 0 nonlinear params (e.g. root LEAF)
    if P == 0:
        phi_dots, sat = eval_basis_columns(ast, np.zeros(0), t_dots, t_dense=t_dense)
        coefs, y_dots_hat = solve_varpro(phi_dots, y_dots)
        phi_dense, _ = eval_basis_columns(ast, np.zeros(0), t_dense, t_dense=t_dense)
        y_rail_hat = phi_dense @ coefs
        return FitResult(
            ast=ast,
            theta=np.zeros(0),
            coefs=coefs,
            y_dots_hat=y_dots_hat,
            y_rail_hat=y_rail_hat,
            t_dense=t_dense,
            dot_rmse=float(np.sqrt(np.mean((y_dots_hat - y_dots) ** 2))),
            rail_rmse=float(np.sqrt(np.mean((y_rail_hat - y_rail) ** 2))),
            k_honest=honest_param_count(ast, np.zeros(0), t_dense=t_dense),
            saturated=sat,
        )

    lo = np.array([s.lo for s in specs], dtype=np.float64)
    hi = np.array([s.hi for s in specs], dtype=np.float64)
    modes = _fft_dominant_modes(t_dense, y_rail)
    freq_indices = [i for i, s in enumerate(specs) if s.role == "freq"]
    knot_indices = [i for i, s in enumerate(specs) if s.role == "knot"]

    eff_starts = max(n_starts, 128) if P >= 6 else n_starts
    # 1. Generate vectorized starts (FFT freq+phase; model-predicted knots if given, else uniform (0,1))
    starts = np.empty((eff_starts, P), dtype=np.float64)
    for b in range(eff_starts):
        for j, s in enumerate(specs):
            starts[b, j] = draw_param(rng, s)
        if freq_indices and b < eff_starts * 3 // 4:
            for k_f, fi in enumerate(freq_indices):
                m_idx = min(k_f, len(modes) - 1) if b % 3 != 2 else int(rng.integers(len(modes)))
                base_w, base_ph = modes[m_idx]
                starts[b, fi] = float(np.clip(base_w * rng.uniform(0.96, 1.04), lo[fi], hi[fi]))
                if fi + 1 < P and specs[fi + 1].role == "phase" and b % 2 == 0:
                    ph_j = ((base_ph + rng.uniform(-0.5, 0.5) + np.pi) % (2 * np.pi)) - np.pi
                    starts[b, fi + 1] = float(np.clip(ph_j, lo[fi + 1], hi[fi + 1]))
        if knot_indices and hint_knots and b < eff_starts // 2:
            for k_i, ki in enumerate(knot_indices):
                hk = hint_knots[min(k_i, len(hint_knots) - 1)]
                starts[b, ki] = float(np.clip(hk + rng.uniform(-0.08, 0.08), 0.01, 0.99))

    # 2. Vectorized batch evaluation on the 256-pt rail with closed-form SVD VarPro
    phi_batch, _ = eval_basis_columns(ast, starts, t_dense, t_dense=t_dense)  # (B, 256, M)
    _, yhat_batch = solve_varpro(phi_batch, y_rail)  # (B, 256)
    rail_errs = np.sqrt(np.mean((yhat_batch - y_rail[None, :]) ** 2, axis=1))
    rail_errs = np.where(np.isfinite(rail_errs), rail_errs, 1e9)

    # Pick top_rail_refine diverse starts (safe finite span when hi == inf)
    order = np.argsort(rail_errs)
    chosen: list[int] = []
    raw_span = hi - lo
    span = np.where(np.isfinite(raw_span), np.maximum(raw_span, 1e-6), 25.0)
    for idx in order:
        if len(chosen) >= top_rail_refine:
            break
        if all(np.linalg.norm((starts[idx] - starts[c]) / span) > 0.12 for c in chosen):
            chosen.append(int(idx))
    if not chosen:
        chosen = [int(order[0])]

    # 3. Refine top starts on the rail with tight max_nfev=60
    def _rail_res(th: np.ndarray) -> np.ndarray:
        phi, _ = eval_basis_columns(ast, th, t_dense, t_dense=t_dense)
        if not np.all(np.isfinite(phi)):
            return np.full_like(y_rail, 1e3)
        _, yh = solve_varpro(phi, y_rail)
        r = yh - y_rail
        return r if np.all(np.isfinite(r)) else np.full_like(y_rail, 1e3)

    rail_refined: list[tuple[float, np.ndarray]] = []
    for idx in chosen:
        try:
            res = least_squares(
                _rail_res,
                starts[idx],
                bounds=(lo, hi),
                max_nfev=60,
                ftol=1e-5,
                xtol=1e-5,
            )
            th_r = np.clip(res.x, lo, hi)
            err_r = float(np.sqrt(np.mean(res.fun**2)))
        except Exception:
            th_r = starts[idx]
            err_r = float(rail_errs[idx])
        rail_refined.append((err_r, th_r))
    rail_refined.sort(key=lambda item: item[0])

    # 4. Polish top_dot_polish on the exact dots (with light rail regularization for sparse stability)
    reg_w = 0.05 if len(t_dots) < 16 else 0.01

    def _dot_res(th: np.ndarray) -> np.ndarray:
        phi_d, _ = eval_basis_columns(ast, th, t_dots, t_dense=t_dense)
        if not np.all(np.isfinite(phi_d)):
            return np.full(len(t_dots) + 16, 1e3)
        c, yh_d = solve_varpro(phi_d, y_dots)
        r_dots = yh_d - y_dots
        # Light anchor on 16 evenly spaced rail points to stop between-dot wild swings
        sub_idx = np.linspace(0, len(t_dense) - 1, 16, dtype=int)
        phi_s, _ = eval_basis_columns(ast, th, t_dense[sub_idx], t_dense=t_dense)
        r_rail = reg_w * (phi_s @ c - y_rail[sub_idx])
        out = np.concatenate([r_dots, r_rail])
        return out if np.all(np.isfinite(out)) else np.full_like(out, 1e3)

    best_fit: FitResult | None = None
    best_obj = float("inf")
    for _, th0 in rail_refined[:top_dot_polish]:
        try:
            res = least_squares(
                _dot_res,
                th0,
                bounds=(lo, hi),
                max_nfev=80,
                ftol=1e-6,
                xtol=1e-6,
            )
            th_f = np.clip(res.x, lo, hi)
        except Exception:
            th_f = th0

        phi_d, sat_d = eval_basis_columns(ast, th_f, t_dots, t_dense=t_dense)
        coefs, y_dots_hat = solve_varpro(phi_d, y_dots)
        phi_r, sat_r = eval_basis_columns(ast, th_f, t_dense, t_dense=t_dense)
        y_rail_hat = phi_r @ coefs
        dot_rmse = float(np.sqrt(np.mean((y_dots_hat - y_dots) ** 2)))
        rail_rmse = float(np.sqrt(np.mean((y_rail_hat - y_rail) ** 2)))
        obj = dot_rmse + 0.1 * rail_rmse
        if obj < best_obj:
            best_obj = obj
            best_fit = FitResult(
                ast=ast,
                theta=th_f,
                coefs=coefs,
                y_dots_hat=y_dots_hat,
                y_rail_hat=y_rail_hat,
                t_dense=t_dense,
                dot_rmse=dot_rmse,
                rail_rmse=rail_rmse,
                k_honest=honest_param_count(ast, th_f, t_dense=t_dense),
                saturated=bool(sat_d or sat_r),
            )

    assert best_fit is not None
    return best_fit


# ----------------------------------------------------------------------------------------------------------
# Dots-only Stage II (sparse-dots fix).
#
# fit_ast() above screens starts on the natural-spline rail and anchors the dot polish to it. On sparse dots
# the spline is wrong between dots, so the fit inherits the spline's error (measured: picks land within 1e-3
# of the spline's dense error on n=5 PK). It also caps exp rates at |a|<=12 per window, which cannot spell a
# fast absorption phase (k_a*T ~ 40 is common): proof = exp(-40 t) is not in {exp(a t): |a|<=12}; widening
# the bound takes 1-compartment oral on 5 dots from .02 to 1e-15.
#
# Here the rail is used only to SEED frequencies (FFT); the objective is the dots, nothing else.
# Rate bound: a rate is only observable if exp(-|a| g_min) is above float eps somewhere between two dots,
# i.e. |a| <= ln(1/eps) / g_min (g_min = smallest dot gap in box units). Beyond that every value is equivalent.
# ----------------------------------------------------------------------------------------------------------
_LN_INV_EPS = float(-np.log(np.finfo(np.float64).eps))


def _fit_bounds(specs, t_dots):
    g_min = float(np.min(np.diff(np.sort(t_dots)))) if len(t_dots) > 1 else 1.0
    r_max = max(_LN_INV_EPS / max(g_min, 1e-6), 12.0)
    lo = np.array([-r_max if s.role == "rate" else s.lo for s in specs], dtype=np.float64)
    hi = np.array([r_max if s.role == "rate" else s.hi for s in specs], dtype=np.float64)
    return lo, hi


def _finalize(ast, th, rail, t_dense):
    phi_d, sat_d = eval_basis_columns(ast, th, rail.t_dots, t_dense=t_dense)
    coefs, y_dots_hat = solve_varpro(phi_d, rail.y_dots)
    phi_r, sat_r = eval_basis_columns(ast, th, t_dense, t_dense=t_dense)
    y_rail_hat = phi_r @ coefs
    y_rail = rail.spline(t_dense)
    return FitResult(
        ast=ast, theta=th, coefs=coefs, y_dots_hat=y_dots_hat, y_rail_hat=y_rail_hat, t_dense=t_dense,
        dot_rmse=float(np.sqrt(np.mean((y_dots_hat - rail.y_dots) ** 2))),
        rail_rmse=float(np.sqrt(np.mean((y_rail_hat - y_rail) ** 2))),
        k_honest=honest_param_count(ast, th, t_dense=t_dense), saturated=bool(sat_d or sat_r),
    )


def dot_residual_fn(ast, t_dots, y_dots, t_dense):
    def res(th):
        phi, _ = eval_basis_columns(ast, th, t_dots, t_dense=t_dense)
        if not np.all(np.isfinite(phi)):
            return np.full(len(t_dots), 1e3)
        _, yh = solve_varpro(phi, y_dots)
        r = yh - y_dots
        return r if np.all(np.isfinite(r)) else np.full(len(t_dots), 1e3)
    return res


def fit_ast_dots(
    ast: Node,
    rail: Rail,
    *,
    n_starts: int = 96,
    n_refine: int = 12,
    hint_knots: list[float] | None = None,
    seed: int = 0,
) -> FitResult:
    """Fit an AST to the exact dots only (VarPro on dots, multistart, wide observable-rate bounds)."""
    rng = np.random.default_rng(seed)
    t_dots, y_dots = rail.t_dots, rail.y_dots
    t_dense = np.linspace(0.0, 1.0, 256)
    specs = collect_param_specs(ast)
    P = len(specs)
    if P == 0:
        return _finalize(ast, np.zeros(0), rail, t_dense)
    lo, hi = _fit_bounds(specs, t_dots)
    modes = _fft_dominant_modes(t_dense, rail.spline(t_dense))
    freq_idx = [i for i, s in enumerate(specs) if s.role == "freq"]
    knot_idx = [i for i, s in enumerate(specs) if s.role == "knot"]
    rate_idx = [i for i, s in enumerate(specs) if s.role == "rate"]

    B = max(n_starts, 32 * P)
    starts = np.empty((B, P))
    for b in range(B):
        for j, s in enumerate(specs):
            starts[b, j] = draw_param(rng, s)
        # half the starts explore the full observable rate range (log-uniform magnitude)
        if b % 2 == 1:
            for i in rate_idx:
                starts[b, i] = rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(np.log(0.3), np.log(hi[i])))
        if freq_idx and b < B * 3 // 4:
            for k_f, fi in enumerate(freq_idx):
                m_idx = min(k_f, len(modes) - 1) if b % 3 != 2 else int(rng.integers(len(modes)))
                w, ph = modes[m_idx]
                starts[b, fi] = float(np.clip(w * rng.uniform(0.9, 1.1), lo[fi], min(hi[fi], 1e6)))
                if fi + 1 < P and specs[fi + 1].role == "phase" and b % 2 == 0:
                    starts[b, fi + 1] = float(((ph + rng.uniform(-0.5, 0.5) + np.pi) % (2 * np.pi)) - np.pi)
        if knot_idx and hint_knots and b < B // 2:
            for k_i, ki in enumerate(knot_idx):
                starts[b, ki] = float(np.clip(hint_knots[min(k_i, len(hint_knots) - 1)] + rng.uniform(-0.08, 0.08), 0.01, 0.99))
    starts = np.clip(starts, lo, np.where(np.isfinite(hi), hi, 1e6))

    with np.errstate(all="ignore"):
        phi_b, _ = eval_basis_columns(ast, starts, t_dots, t_dense=t_dense)
        _, yh_b = solve_varpro(phi_b, y_dots)
    errs = np.sqrt(np.mean((yh_b - y_dots[None, :]) ** 2, axis=1))
    errs = np.where(np.isfinite(errs), errs, 1e9)
    order = np.argsort(errs)
    span = np.where(np.isfinite(hi - lo), np.maximum(hi - lo, 1e-6), 25.0)
    chosen: list[int] = []
    for idx in order:
        if len(chosen) >= n_refine:
            break
        if all(np.linalg.norm((starts[idx] - starts[c]) / span) > 0.05 for c in chosen):
            chosen.append(int(idx))

    res_fn = dot_residual_fn(ast, t_dots, y_dots, t_dense)
    best_th, best_e = starts[order[0]], float(errs[order[0]])
    for idx in chosen:
        try:
            with np.errstate(all="ignore"):
                r = least_squares(res_fn, starts[idx], bounds=(lo, hi), max_nfev=300, ftol=1e-12, xtol=1e-12, gtol=1e-12)
            e = float(np.sqrt(np.mean(r.fun**2)))
            if e < best_e:
                best_e, best_th = e, np.clip(r.x, lo, hi)
        except Exception:
            continue
    return _finalize(ast, best_th, rail, t_dense)
