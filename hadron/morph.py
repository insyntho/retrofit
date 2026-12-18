"""Hadron Two-Story Causal Symbolic ODE Morphogenesis (Pure Evolutionary, Single ODE).

Zero neural networks. Zero swarms. Zero piecewise C0 glue-switches. Zero hardcoded ODE templates.
Every organism is strictly ONE single continuous symbolic differential equation:
  - Order 1: ``y' = F(t, y)``
  - Order 2: ``y'' = F(t, y, y')``

Story 1 — Causal Dot-by-Dot Growth & Continuous Whole-Past Bending:
  - Starts at P_0 -> P_1 with minimal complexity-1 ``y' = 0`` and bends onto T_0
    by evolutionary induction (not hardcoded).
  - Reveals one dot P_{k+1} at a time. Rolls the current living symbolic ODE forward:
    if its inertia already carries it through P_{k+1}, it glides straight on; if it
    overshoots, the SINGLE living organism mutates and bends continuously across the
    ENTIRE past [P_0 .. P_k] (zero ringing, y >= 0, least-action energy) without
    ever redrawing from zero or swapping in unrelated organisms.

Story 2 — Whole-Curve Symbolic Optimization & Honest Ranking:
  - Once P_{N-1} is reached, continuously polishes and prunes redundant symbolic
    branches until convergence.
  - Strips internal dimensionless numbers to ``k1, k2, ...`` and ranks discovered
    symbolic ODEs strictly best-to-worst for independent Stage II raw-unit fitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hadron.gauge import GaugeSlice
from hadron.ode_tree import (
    SymbolicOrganism,
    Trajectory,
    compile_expr_param,
    integrate_organism,
    mutate_regime_homotopy,
    promote_to_order2_homotopy,
)

RENDER_GRID: np.ndarray = np.linspace(0.0, 1.0, 96, dtype=np.float64)


@dataclass
class MorphConfig:
    """Hyperparameters for Two-Story Single-ODE Symbolic Morphogenesis."""

    hit_tol: float = 0.026  # dot reach tolerance in dimensionless [0, 1] space
    max_story1_gens_per_dot: int = 8  # max bending gens per revealed dot
    story2_max_gens: int = 26  # max whole-curve polish & simplification gens
    story2_patience: int = 7  # stop Story 2 early once nothing improves
    mutations_per_gen: int = 16  # open-ended GP structural trials per gen
    es_bend_steps: int = 16  # evolutionary continuous bending steps on finalists
    comp_weight_s1: float = 0.0024  # Occam simplicity weight during Story 1
    comp_weight_s2: float = 0.0038  # stronger Occam pruning weight during Story 2
    seed: int = 42


@dataclass
class MorphFrame:
    """Single continuous generation snapshot during Story 1 or Story 2."""

    gen: int
    story: int  # 1 = causal dot-by-dot growth, 2 = whole-curve optimization
    active_k: int  # index of furthest revealed target dot (1 .. N-1)
    event: str
    note: str
    ode_symbolic: str
    ode_concrete: str
    order: int
    complexity: float
    dot_rmse: float
    loss: float
    ts: list[float]  # living curve x coords (0 .. tau[active_k])
    ys: list[float]  # living curve y coords
    overshoot_ts: list[float] = field(default_factory=list)
    overshoot_ys: list[float] = field(default_factory=list)
    tree_dict: dict[str, Any] = field(default_factory=dict)


@dataclass
class SymbolicCandidate:
    """Score-ranked parameter-free symbolic ODE candidate emitted at the end of Story 2."""

    symbolic_ode: str
    concrete_ode: str
    order: int
    complexity: float
    dot_rmse: float
    max_dot_err: float
    ring_penalty: float
    y_min: float
    score: float
    organism: SymbolicOrganism


@dataclass
class MorphResult:
    """Full Two-Story evolution output on a single curve."""

    taus: np.ndarray
    yn: np.ndarray
    winner: SymbolicOrganism
    winner_traj: Trajectory
    pareto_odes: list[SymbolicCandidate]
    frames: list[MorphFrame]
    story1_gens: int
    story2_gens: int


# =========================================================================
# Physics, Zero-Ringing & Least-Action Evaluation (Strictly on Revealed Prefix!)
# =========================================================================


def _compute_physics_penalty(
    traj: Trajectory, taus: np.ndarray, yn: np.ndarray
) -> float:
    """Penalize inter-dot ringing, wild excursions, and gratuitous excess speed (least action)."""
    m = len(taus)
    if m < 2 or traj.ts.size < 3:
        return 0.0

    pen = 0.0
    ts = traj.ts
    ys = traj.ys
    dys = traj.dys
    chord_slopes = np.diff(yn) / np.maximum(np.diff(taus), 1e-6)

    for j in range(m - 1):
        ta, tb = float(taus[j]), float(taus[j + 1])
        mask = (ts >= ta - 1e-9) & (ts <= tb + 1e-9)
        t_seg = ts[mask]
        y_seg = ys[mask]
        dy_seg = dys[mask]
        if y_seg.size < 3:
            continue

        prev_s = float(chord_slopes[j - 1]) if j > 0 else float(chord_slopes[j])
        cur_s = float(chord_slopes[j])
        next_s = (
            float(chord_slopes[j + 1]) if j + 1 < len(chord_slopes) else float(chord_slopes[j])
        )

        # 1. Anti-ringing: count derivative sign flips inside [ta, tb]
        sgn = np.where(dy_seg > 0.04, 1, np.where(dy_seg < -0.04, -1, 0))
        nz = sgn[sgn != 0]
        flips = int(np.sum(nz[1:] != nz[:-1])) if nz.size > 1 else 0

        y_lo = min(float(yn[j]), float(yn[j + 1]))
        y_hi = max(float(yn[j]), float(yn[j + 1]))
        if flips >= 2:
            pen += 0.45 * (flips - 1)
        elif flips == 1:
            is_extrema_zone = (
                (prev_s * next_s <= 0.02) or (prev_s * cur_s <= 0.02) or (cur_s * next_s <= 0.02)
            )
            if not is_extrema_zone:
                exc = max(0.0, float(np.max(y_seg)) - y_hi) + max(0.0, y_lo - float(np.min(y_seg)))
                pen += 0.12 + 2.0 * exc

        # 2. Envelope bound against wild overshoot spikes
        span_h = max(0.15, y_hi - y_lo)
        over_hi = max(0.0, float(np.max(y_seg)) - (y_hi + 0.35 * span_h + 0.14))
        over_lo = max(0.0, (y_lo - 0.25 * span_h - 0.08) - float(np.min(y_seg)))
        pen += 3.0 * (over_hi + over_lo)

        # 3. Principle of Least Action: penalize excess velocity beyond natural chord speed
        #    (prevents premature wall-slams like plummeting to 0 at t=0.15 when P1 is at t=0.33!)
        span_dt = max(tb - ta, 1e-6)
        dt_s = np.maximum(np.diff(t_seg), 0.0)
        v_mid = 0.5 * (dy_seg[:-1] + dy_seg[1:])
        seg_rms = math.sqrt(float(np.sum((v_mid * v_mid) * dt_s)) / span_dt)
        seg_max_v = float(np.max(np.abs(dy_seg)))
        ref_spd = max(abs(cur_s), 0.6 * max(abs(prev_s), abs(next_s)), 0.5)
        if seg_rms > 1.25 * ref_spd:
            pen += 0.035 * (seg_rms / ref_spd - 1.25)
        if seg_max_v > 1.50 * ref_spd:
            pen += 0.014 * (seg_max_v / ref_spd - 1.50)

    max_chord = float(np.max(np.abs(chord_slopes))) if chord_slopes.size else 1.0
    slope_cap = max(8.0, 2.5 * max_chord)
    if traj.max_slope > slope_cap:
        pen += 0.02 * (traj.max_slope - slope_cap)

    return float(pen)


@dataclass
class EvalMetrics:
    loss: float
    dot_rmse: float
    head_err: float
    max_dot_err: float
    ring_pen: float
    floor_pen: float
    traj: Trajectory


def evaluate_prefix(
    org: SymbolicOrganism,
    taus: np.ndarray,
    yn: np.ndarray,
    *,
    comp_weight: float,
    head_weight: float = 0.45,
) -> EvalMetrics:
    """Score the living symbolic ODE ONLY on revealed dots ``taus[0..m], yn[0..m]``."""
    t0 = float(taus[0])
    y0 = float(yn[0])
    t_end = float(taus[-1])
    traj = integrate_organism(org, t0, y0, t_end)
    if traj.exploded or traj.ts.size < 2:
        return EvalMetrics(1e6, 1e3, 1e3, 1e3, 1e3, 1e3, traj)

    y_pred = traj.eval(taus)
    errs = np.abs(y_pred - yn)
    dot_rmse = float(np.sqrt(np.mean(errs * errs)))
    head_err = float(errs[-1])
    max_dot_err = float(np.max(errs))
    ring_pen = _compute_physics_penalty(traj, taus, yn)
    floor_pen = (
        6.0 * traj.floor_l2 + 3.5 * max(0.0, -traj.y_min) if traj.y_min < -1e-4 else 0.0
    )
    comp_pen = comp_weight * org.complexity()
    loss = (
        dot_rmse
        + head_weight * head_err
        + 0.25 * max_dot_err
        + ring_pen
        + floor_pen
        + comp_pen
    )
    return EvalMetrics(loss, dot_rmse, head_err, max_dot_err, ring_pen, floor_pen, traj)


def _fast_loss_compiled(
    order: int,
    fn: Any,
    flat_params: list[float],
    p_len: int,
    taus_l: list[float],
    yn_l: list[float],
    chord_slopes: list[float],
    slope_cap: float,
    comp_pen: float,
    head_weight: float,
) -> float:
    """Zero-allocation pure-Python RK4 loss across exact dot knots taus_l[0..m]."""
    m = len(taus_l)
    y = yn_l[0]
    p_slice = flat_params[:p_len]
    v = flat_params[p_len] if order == 2 else 0.0
    t0 = taus_l[0]

    sq_err_sum = 0.0
    max_err = 0.0
    head_err = 0.0
    y_min = y
    floor_sq = 0.0
    phys_pen = 0.0
    max_slope = 0.0

    for j in range(m - 1):
        ta = taus_l[j]
        tb = taus_l[j + 1]
        span_dt = tb - ta
        n_sub = max(3, int(math.ceil(span_dt / 0.018)))
        dt = span_dt / n_sub
        t = ta
        seg_min = y
        seg_max = y
        seg_vel_sq = 0.0
        seg_max_v = 0.0
        prev_sgn = 0
        flips = 0

        if order == 1:
            for _ in range(n_sub):
                tl = t - t0
                k1 = fn(tl, y, 0.0, p_slice)
                k2 = fn(tl + 0.5 * dt, y + 0.5 * dt * k1, 0.0, p_slice)
                k3 = fn(tl + 0.5 * dt, y + 0.5 * dt * k2, 0.0, p_slice)
                k4 = fn(tl + dt, y + dt * k3, 0.0, p_slice)
                dy_s = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                y_prev = y
                y = y + dt * dy_s
                t = t + dt
                if not math.isfinite(y) or y > 4.5 or y < -4.5 or dy_s > 240.0 or dy_s < -240.0:
                    return 1e6
                ay = abs(dy_s)
                seg_vel_sq += dy_s * dy_s * dt
                if ay > seg_max_v:
                    seg_max_v = ay
                if ay > max_slope:
                    max_slope = ay
                if y < seg_min:
                    seg_min = y
                if y > seg_max:
                    seg_max = y
                if y < y_min:
                    y_min = y
                if y < 0.0 or y_prev < 0.0:
                    neg = -0.5 * (y_prev + y)
                    if neg > 0.0:
                        floor_sq += neg * neg * dt
                s = 1 if dy_s > 0.04 else (-1 if dy_s < -0.04 else 0)
                if s != 0:
                    if prev_sgn != 0 and s != prev_sgn:
                        flips += 1
                    prev_sgn = s
        else:
            for _ in range(n_sub):
                tl = t - t0
                a1 = fn(tl, y, v, p_slice)
                v2 = v + 0.5 * dt * a1
                a2 = fn(tl + 0.5 * dt, y + 0.5 * dt * v, v2, p_slice)
                v3 = v + 0.5 * dt * a2
                a3 = fn(tl + 0.5 * dt, y + 0.5 * dt * v2, v3, p_slice)
                v4 = v + dt * a3
                a4 = fn(tl + dt, y + dt * v3, v4, p_slice)
                y_prev = y
                v_prev = v
                y = y + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
                v = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
                t = t + dt
                if (
                    not math.isfinite(y)
                    or not math.isfinite(v)
                    or y > 4.5
                    or y < -4.5
                    or v > 240.0
                    or v < -240.0
                ):
                    return 1e6
                vm = 0.5 * (v_prev + v)
                seg_vel_sq += vm * vm * dt
                av = abs(v)
                if av > seg_max_v:
                    seg_max_v = av
                if av > max_slope:
                    max_slope = av
                if y < seg_min:
                    seg_min = y
                if y > seg_max:
                    seg_max = y
                if y < y_min:
                    y_min = y
                if y < 0.0 or y_prev < 0.0:
                    neg = -0.5 * (y_prev + y)
                    if neg > 0.0:
                        floor_sq += neg * neg * dt
                s = 1 if v > 0.04 else (-1 if v < -0.04 else 0)
                if s != 0:
                    if prev_sgn != 0 and s != prev_sgn:
                        flips += 1
                    prev_sgn = s

        err = abs(y - yn_l[j + 1])
        sq_err_sum += err * err
        if err > max_err:
            max_err = err
        head_err = err

        ps = chord_slopes[j - 1] if j > 0 else chord_slopes[j]
        cs = chord_slopes[j]
        ns = chord_slopes[j + 1] if j + 1 < len(chord_slopes) else chord_slopes[j]
        ya, yb = yn_l[j], yn_l[j + 1]
        y_lo = ya if ya < yb else yb
        y_hi = yb if yb > ya else ya
        if flips >= 2:
            phys_pen += 0.45 * (flips - 1)
        elif flips == 1:
            if not (ps * ns <= 0.02 or ps * cs <= 0.02 or cs * ns <= 0.02):
                exc = max(0.0, seg_max - y_hi) + max(0.0, y_lo - seg_min)
                phys_pen += 0.12 + 2.0 * exc
        span_h = max(0.15, y_hi - y_lo)
        over_hi = max(0.0, seg_max - (y_hi + 0.35 * span_h + 0.14))
        over_lo = max(0.0, (y_lo - 0.25 * span_h - 0.08) - seg_min)
        phys_pen += 3.0 * (over_hi + over_lo)

        # Principle of Least Action excess-velocity check
        seg_rms = math.sqrt(seg_vel_sq / max(span_dt, 1e-6))
        ref_spd = max(abs(cs), 0.6 * max(abs(ps), abs(ns)), 0.5)
        if seg_rms > 1.25 * ref_spd:
            phys_pen += 0.035 * (seg_rms / ref_spd - 1.25)
        if seg_max_v > 1.50 * ref_spd:
            phys_pen += 0.014 * (seg_max_v / ref_spd - 1.50)

    if max_slope > slope_cap:
        phys_pen += 0.02 * (max_slope - slope_cap)

    dot_rmse = math.sqrt(sq_err_sum / m)
    floor_pen = 6.0 * math.sqrt(floor_sq) + 3.5 * max(0.0, -y_min) if y_min < -1e-4 else 0.0
    return dot_rmse + head_weight * head_err + 0.25 * max_err + phys_pen + floor_pen + comp_pen


def _bend_params_evolutionary(
    org: SymbolicOrganism,
    taus: np.ndarray,
    yn: np.ndarray,
    rng: np.random.Generator,
    *,
    comp_weight: float,
    head_weight: float,
    n_steps: int = 16,
    step_scale: float = 0.85,
    eval_full: bool = True,
    probe_scales: bool = False,
) -> tuple[SymbolicOrganism, EvalMetrics | float]:
    """Zero-allocation evolutionary (1+lambda) + coordinate shape bending (zero scipy.optimize!)."""
    reg = org.regime
    fn, p_init = compile_expr_param(reg.tree)
    p_len = len(p_init)
    flat_params = list(p_init)
    if reg.order == 2:
        flat_params.append(float(reg.v0))

    d = len(flat_params)
    if d == 0:
        cand0 = org.clone()
        m0 = evaluate_prefix(cand0, taus, yn, comp_weight=comp_weight, head_weight=head_weight)
        return cand0, (m0 if eval_full else m0.loss)

    taus_l = [float(x) for x in taus]
    yn_l = [float(y) for y in yn]
    chord_slopes = [
        (yn_l[i + 1] - yn_l[i]) / max(taus_l[i + 1] - taus_l[i], 1e-6)
        for i in range(len(taus_l) - 1)
    ]
    slope_cap = max(8.0, 2.5 * max((abs(s) for s in chord_slopes), default=1.0))
    comp_pen = comp_weight * org.complexity()
    order = reg.order

    best_p = list(flat_params)
    best_loss = _fast_loss_compiled(
        order, fn, best_p, p_len, taus_l, yn_l, chord_slopes, slope_cap, comp_pen, head_weight
    )

    # General multi-scale coarse probe on fresh GP trees (spans slow & stiff frequencies cleanly!)
    if probe_scales and p_len <= 4:
        for j in range(p_len):
            orig_v = best_p[j]
            for probe in (-220.0, -60.0, -12.0, -1.5, 1.5, 18.0, 90.0):
                best_p[j] = probe
                loss = _fast_loss_compiled(
                    order,
                    fn,
                    best_p,
                    p_len,
                    taus_l,
                    yn_l,
                    chord_slopes,
                    slope_cap,
                    comp_pen,
                    head_weight,
                )
                if loss + 1e-6 < best_loss:
                    best_loss = loss
                    orig_v = probe
                else:
                    best_p[j] = orig_v

    sigma = step_scale
    for step in range(n_steps):
        improved = False
        if step % 2 == 0:
            for j in range(d):
                delta = sigma * max(0.28, abs(best_p[j]) * 0.40)
                orig_v = best_p[j]
                for sgn in (1.0, -1.0):
                    nv = orig_v + sgn * delta
                    nv = 450.0 if nv > 450.0 else (-450.0 if nv < -450.0 else nv)
                    best_p[j] = nv
                    loss = _fast_loss_compiled(
                        order,
                        fn,
                        best_p,
                        p_len,
                        taus_l,
                        yn_l,
                        chord_slopes,
                        slope_cap,
                        comp_pen,
                        head_weight,
                    )
                    if loss + 1e-7 < best_loss:
                        best_loss = loss
                        orig_v = nv
                        improved = True
                        break
                    best_p[j] = orig_v
        else:
            for _ in range(3):
                trial = [
                    max(
                        -450.0,
                        min(
                            450.0,
                            best_p[j]
                            + float(rng.normal()) * sigma * max(0.22, abs(best_p[j]) * 0.38),
                        ),
                    )
                    for j in range(d)
                ]
                loss = _fast_loss_compiled(
                    order,
                    fn,
                    trial,
                    p_len,
                    taus_l,
                    yn_l,
                    chord_slopes,
                    slope_cap,
                    comp_pen,
                    head_weight,
                )
                if loss + 1e-7 < best_loss:
                    best_loss = loss
                    best_p = trial
                    improved = True

        if improved:
            sigma = min(12.0, sigma * 1.32)
        else:
            sigma *= 0.56
            if sigma < 0.008:
                break

    best_org = org.clone()
    best_org.set_params(np.asarray(best_p, dtype=np.float64))
    if not eval_full:
        return best_org, best_loss
    best_m = evaluate_prefix(best_org, taus, yn, comp_weight=comp_weight, head_weight=head_weight)
    return best_org, best_m


def _screen_and_refine(
    trials: list[tuple[SymbolicOrganism, str]],
    taus: np.ndarray,
    yn: np.ndarray,
    rng: np.random.Generator,
    *,
    comp_weight: float,
    head_weight: float,
    screen_steps: int = 7,
    refine_steps: int = 18,
    top_k: int = 3,
    probe_scales: bool = True,
) -> list[tuple[SymbolicOrganism, EvalMetrics, str]]:
    """Two-stage evolutionary screening: fast bend on all trials, deep bend on top finalists."""
    if not trials:
        return []
    screened: list[tuple[float, SymbolicOrganism, str]] = []
    for cand, tag in trials:
        c_s, l_s = _bend_params_evolutionary(
            cand,
            taus,
            yn,
            rng,
            comp_weight=comp_weight,
            head_weight=head_weight,
            n_steps=screen_steps,
            step_scale=0.95,
            eval_full=False,
            probe_scales=probe_scales,
        )
        screened.append((float(l_s), c_s, tag))  # type: ignore[arg-type]

    screened.sort(key=lambda item: item[0])
    results: list[tuple[SymbolicOrganism, EvalMetrics, str]] = []
    seen_sym: set[str] = set()
    for _, cand_s, tag in screened:
        sym = cand_s.to_symbolic_str()
        if sym in seen_sym:
            continue
        seen_sym.add(sym)
        c_opt, m_opt = _bend_params_evolutionary(
            cand_s,
            taus,
            yn,
            rng,
            comp_weight=comp_weight,
            head_weight=head_weight,
            n_steps=refine_steps,
            step_scale=0.55,
            eval_full=True,
            probe_scales=False,
        )
        results.append((c_opt, m_opt, tag))  # type: ignore[arg-type]
        if len(results) >= top_k:
            break
    return results


def _try_structural_simplifications(
    org: SymbolicOrganism,
    taus: np.ndarray,
    yn: np.ndarray,
    rng: np.random.Generator,
    *,
    comp_weight: float,
) -> list[tuple[SymbolicOrganism, EvalMetrics]]:
    """Systematically test dropping every redundant branch or weak constant (Story 2 pruning!)."""
    trials: list[tuple[SymbolicOrganism, str]] = []
    seen: set[str] = {org.to_symbolic_str()}
    reg = org.regime

    # 1. Try zeroing each constant (prunes weak additive terms via simplify_expr!)
    consts = reg.tree.collect_consts()
    for c_i in range(len(consts)):
        cand = org.clone()
        c_list = cand.regime.tree.collect_consts()
        if c_i < len(c_list):
            c_list[c_i].val = 0.0
            cand.simplify()
            sym = cand.to_symbolic_str()
            if cand.complexity() < org.complexity() - 0.1 and sym not in seen:
                seen.add(sym)
                trials.append((cand, "prune"))

    # 2. Try hoisting left/right children of binary ops
    nodes = reg.tree.collect_nodes()
    for n_i, (nd, _parent, _slot, _d) in enumerate(nodes):
        if nd.op in ("+", "-", "*", "/") and nd.left is not None and nd.right is not None:
            for side in ("left", "right"):
                cand = org.clone()
                c_nodes = cand.regime.tree.collect_nodes()
                c_nd, c_par, c_sl, _ = c_nodes[n_i]
                repl = c_nd.left.clone() if side == "left" else c_nd.right.clone()  # type: ignore[union-attr]
                if c_par is None:
                    cand.regime.tree = repl
                elif c_sl == "left":
                    c_par.left = repl
                else:
                    c_par.right = repl
                cand.simplify()
                sym = cand.to_symbolic_str()
                if cand.complexity() < org.complexity() - 0.1 and sym not in seen:
                    seen.add(sym)
                    trials.append((cand, "prune"))

    screened = _screen_and_refine(
        trials,
        taus,
        yn,
        rng,
        comp_weight=comp_weight,
        head_weight=0.15,
        screen_steps=6,
        refine_steps=14,
        top_k=4,
        probe_scales=False,
    )
    return [(c, m) for c, m, _ in screened]


def _subsample_xy(
    ts: np.ndarray, ys: np.ndarray, max_pts: int = 80
) -> tuple[list[float], list[float]]:
    if ts.size <= max_pts:
        return [round(float(x), 4) for x in ts], [round(float(y), 4) for y in ys]
    idx = np.unique(np.round(np.linspace(0, ts.size - 1, max_pts)).astype(np.int64))
    return [round(float(ts[i]), 4) for i in idx], [round(float(ys[i]), 4) for i in idx]


def _make_frame(
    gen: int,
    story: int,
    active_k: int,
    event: str,
    note: str,
    org: SymbolicOrganism,
    metrics: EvalMetrics,
    overshoot: Trajectory | None = None,
) -> MorphFrame:
    tx, ty = _subsample_xy(metrics.traj.ts, metrics.traj.ys, max_pts=80)
    ox, oy = (
        _subsample_xy(overshoot.ts, overshoot.ys, max_pts=56)
        if overshoot is not None and not overshoot.exploded
        else ([], [])
    )
    return MorphFrame(
        gen=gen,
        story=story,
        active_k=active_k,
        event=event,
        note=note,
        ode_symbolic=org.to_symbolic_str(),
        ode_concrete=org.to_concrete_str(),
        order=org.order,
        complexity=round(org.complexity(), 2),
        dot_rmse=round(metrics.dot_rmse, 5),
        loss=round(metrics.loss, 5),
        ts=tx,
        ys=ty,
        overshoot_ts=ox,
        overshoot_ys=oy,
        tree_dict=org.regime.to_dict(),
    )


def _update_archive(
    archive: dict[str, SymbolicCandidate],
    org: SymbolicOrganism,
    m: EvalMetrics,
) -> None:
    if m.traj.exploded or m.loss > 50.0:
        return
    clean = org.clone().simplify()
    sym = clean.to_symbolic_str()
    cand = SymbolicCandidate(
        symbolic_ode=sym,
        concrete_ode=clean.to_concrete_str(),
        order=clean.order,
        complexity=round(clean.complexity(), 2),
        dot_rmse=round(m.dot_rmse, 5),
        max_dot_err=round(m.max_dot_err, 5),
        ring_penalty=round(m.ring_pen, 5),
        y_min=round(m.traj.y_min, 5),
        score=round(m.loss, 5),
        organism=clean,
    )
    prev = archive.get(sym)
    if prev is None or cand.score < prev.score:
        archive[sym] = cand


def evolve_curve_morphogenesis(
    tau: np.ndarray,
    yn: np.ndarray,
    cfg: MorphConfig | None = None,
) -> MorphResult:
    """Run honest Two-Story Single-ODE Morphogenesis on a dimensionless curve ``(tau, yn)``.

    Strictly ONE single living organism evolves continuously from Big Bang ``y' = 0``:
      - Story 1 reveals dots causally P_1 .. P_{N-1}, continuously bending & mutating
        the living symbolic ODE across the entire past [P_0 .. P_k] (zero beam swaps,
        zero piecewise C0 switches, zero hardcoded ODE templates).
      - Story 2 polishes & prunes the whole curve and emits strictly score-ranked
        pure symbolic ODEs ready for Stage II raw-unit fitting.
    """
    cfg = cfg or MorphConfig()
    rng = np.random.default_rng(cfg.seed)
    taus = np.asarray(tau, dtype=np.float64)
    ys = np.asarray(yn, dtype=np.float64)
    n = int(taus.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 dots, got {n}.")

    frames: list[MorphFrame] = []
    gen = 0

    # =====================================================================
    # GEN 0 -> GEN 1: Big Bang induction on P_0 -> P_1 (NOT hardcoded!)
    # =====================================================================
    living = SymbolicOrganism.create_big_bang(slope=0.0)
    m0 = evaluate_prefix(
        living, taus[:2], ys[:2], comp_weight=cfg.comp_weight_s1, head_weight=0.8
    )
    frames.append(
        _make_frame(
            gen,
            1,
            1,
            "big_bang",
            "Big Bang at P0: minimal 1-node ODE y' = 0 senses target P1 along T0.",
            living,
            m0,
        )
    )

    gen += 1
    living, m1_raw = _bend_params_evolutionary(
        living,
        taus[:2],
        ys[:2],
        rng,
        comp_weight=cfg.comp_weight_s1,
        head_weight=0.8,
        n_steps=20,
        step_scale=1.5,
        eval_full=True,
    )
    assert isinstance(m1_raw, EvalMetrics)
    m1 = m1_raw
    frames.append(
        _make_frame(
            gen,
            1,
            1,
            "bend",
            "By induction, simplest ODE y' = k1 bends straight onto 1D trajectory T0 and hits P1!",
            living,
            m1,
        )
    )

    # =====================================================================
    # STORY 1: Causal Dot-by-Dot Growth + Continuous Whole-Past Bending
    # =====================================================================
    for k in range(1, n - 1):
        target_idx = k + 1
        t_sub = taus[: target_idx + 1]
        y_sub = ys[: target_idx + 1]

        # Step A: Honest inertial rollout of the CURRENT living symbolic ODE to P_{k+1}
        m_roll = evaluate_prefix(
            living, t_sub, y_sub, comp_weight=cfg.comp_weight_s1, head_weight=0.5
        )
        overshoot_traj = m_roll.traj

        # Check if the current ODE's inertia ALREADY carries it through P_{k+1} unseen!
        if (
            not m_roll.traj.exploded
            and m_roll.head_err <= cfg.hit_tol
            and m_roll.max_dot_err <= cfg.hit_tol * 1.6
            and m_roll.floor_pen < 0.02
            and m_roll.ring_pen < 0.05
        ):
            gen += 1
            frames.append(
                _make_frame(
                    gen,
                    1,
                    target_idx,
                    "glide_hit",
                    (
                        f"Inertial hit! Living ODE from [P0..P{k}] already curves through "
                        f"unseen P{target_idx} (err {m_roll.head_err:.3f}) — zero bending needed!"
                    ),
                    living,
                    m_roll,
                )
            )
            continue

        # Otherwise: current ODE missed P_{k+1}! Record the exact honest inertial overshoot
        gen += 1
        frames.append(
            _make_frame(
                gen,
                1,
                target_idx,
                "overshoot",
                (
                    f"P{target_idx} revealed: current ODE overshoots by {m_roll.head_err:.3f} "
                    f"-> bending ENTIRE past [P0..P{k}]!"
                ),
                living,
                m_roll,
                overshoot=overshoot_traj,
            )
        )

        best_org = living.clone()
        best_m = m_roll

        # First smoothly bend ONLY the existing living ODE's parameters across [P_0..P_{k+1}]
        bent_cur, m_bent_raw = _bend_params_evolutionary(
            living,
            t_sub,
            y_sub,
            rng,
            comp_weight=cfg.comp_weight_s1,
            head_weight=0.5,
            n_steps=cfg.es_bend_steps,
            eval_full=True,
        )
        assert isinstance(m_bent_raw, EvalMetrics)
        if m_bent_raw.loss + 1e-5 < best_m.loss:
            best_org, best_m = bent_cur, m_bent_raw
            gen += 1
            frames.append(
                _make_frame(
                    gen,
                    1,
                    target_idx,
                    "bend",
                    (
                        f"Bent current ODE parameters across entire past [P0..P{k}] "
                        f"-> RMSE {best_m.dot_rmse:.4f}."
                    ),
                    best_org,
                    best_m,
                    overshoot=overshoot_traj,
                )
            )

        # Keep mutating ONLY the single living organism until P_{k+1} is caught cleanly!
        for sub_g in range(cfg.max_story1_gens_per_dot):
            if (
                not best_m.traj.exploded
                and best_m.head_err <= cfg.hit_tol
                and best_m.max_dot_err <= cfg.hit_tol * 1.6
                and best_m.floor_pen < 0.02
                and best_m.ring_pen < 0.05
            ):
                break

            trials: list[tuple[SymbolicOrganism, str]] = []

            # 1. Pure open-ended GP homotopy mutations directly off best_org
            for _ in range(cfg.mutations_per_gen):
                par = best_org.clone()
                par.regime = mutate_regime_homotopy(
                    par.regime, rng, allow_grow=True, allow_prune=(sub_g > 1)
                )
                trials.append((par, "mutate"))

            # 2. Pure minimal Order-2 momentum lift (ZERO templates: y'' = c or y'' = eps*var!)
            if best_org.order == 1 and target_idx >= 2:
                init_sl = (float(y_sub[1]) - float(y_sub[0])) / max(
                    float(t_sub[1]) - float(t_sub[0]), 1e-4
                )
                for _ in range(4):
                    p2 = best_org.clone()
                    p2.regime = promote_to_order2_homotopy(
                        p2.regime, float(y_sub[0]), rng, init_slope=init_sl
                    )
                    trials.append((p2, "mutate"))

            finalists = _screen_and_refine(
                trials,
                t_sub,
                y_sub,
                rng,
                comp_weight=cfg.comp_weight_s1,
                head_weight=0.5,
                screen_steps=7,
                refine_steps=cfg.es_bend_steps,
                top_k=3,
                probe_scales=True,
            )
            gen_improved = False
            for c_opt, m_opt, _ in finalists:
                if m_opt.loss + 1e-4 < best_m.loss:
                    best_org, best_m = c_opt, m_opt
                    gen_improved = True

            if gen_improved:
                gen += 1
                best_org = best_org.simplify()
                frames.append(
                    _make_frame(
                        gen,
                        1,
                        target_idx,
                        "mutate",
                        (
                            f"Evolved living symbolic ODE & bent entire past [P0..P{k}] "
                            f"-> RMSE {best_m.dot_rmse:.4f}."
                        ),
                        best_org,
                        best_m,
                        overshoot=overshoot_traj,
                    )
                )

        living = best_org.clone().simplify()

    story1_gens = gen

    # =====================================================================
    # STORY 2: Whole-Curve Symbolic Optimization & Honest Score Ranking
    # =====================================================================
    archive: dict[str, SymbolicCandidate] = {}
    full_m = evaluate_prefix(
        living, taus, ys, comp_weight=cfg.comp_weight_s2, head_weight=0.15
    )
    _update_archive(archive, living, full_m)

    gen += 1
    frames.append(
        _make_frame(
            gen,
            2,
            n - 1,
            "polish",
            (
                "Story 1 complete! Entering Story 2: whole-curve symbolic optimization "
                "& Occam pruning."
            ),
            living,
            full_m,
        )
    )

    init_sl_full = (float(ys[1]) - float(ys[0])) / max(float(taus[1]) - float(taus[0]), 1e-4)
    stagnant = 0

    for s2_step in range(cfg.story2_max_gens):
        improved_s2 = False
        best_ev = "polish"

        # 1. Whole-curve continuous evolutionary shape polish
        polished, m_pol_raw = _bend_params_evolutionary(
            living,
            taus,
            ys,
            rng,
            comp_weight=cfg.comp_weight_s2,
            head_weight=0.15,
            n_steps=22,
            step_scale=0.50,
            eval_full=True,
            probe_scales=(s2_step == 0),
        )
        assert isinstance(m_pol_raw, EvalMetrics)
        _update_archive(archive, polished, m_pol_raw)
        if m_pol_raw.loss + 1e-4 < full_m.loss:
            living, full_m = polished, m_pol_raw
            improved_s2 = True
            best_ev = "polish"

        # 2. Explicit symbolic pruning / bloat removal
        if s2_step % 2 == 0:
            for s_org, s_m in _try_structural_simplifications(
                living, taus, ys, rng, comp_weight=cfg.comp_weight_s2
            ):
                _update_archive(archive, s_org, s_m)
                if s_m.loss + 1e-4 < full_m.loss:
                    living, full_m = s_org, s_m
                    improved_s2 = True
                    best_ev = "prune"

        # 3. Open-ended whole-curve GP mutations directly off living organism
        s2_trials: list[tuple[SymbolicOrganism, str]] = []
        for _ in range(cfg.mutations_per_gen):
            cand = living.clone()
            cand.regime = mutate_regime_homotopy(
                cand.regime, rng, allow_grow=(full_m.dot_rmse > 0.010), allow_prune=True
            )
            s2_trials.append((cand, "polish"))

        if full_m.dot_rmse > 0.025 and living.order == 1 and s2_step in (0, 3):
            for _ in range(3):
                p2 = living.clone()
                p2.regime = promote_to_order2_homotopy(
                    p2.regime, float(ys[0]), rng, init_slope=init_sl_full
                )
                s2_trials.append((p2, "polish"))

        s2_finalists = _screen_and_refine(
            s2_trials,
            taus,
            ys,
            rng,
            comp_weight=cfg.comp_weight_s2,
            head_weight=0.15,
            screen_steps=7,
            refine_steps=20,
            top_k=4,
            probe_scales=True,
        )
        for c_opt, m_opt, _ in s2_finalists:
            _update_archive(archive, c_opt, m_opt)
            if m_opt.loss + 1e-4 < full_m.loss:
                prev_comp = living.complexity()
                living, full_m = c_opt, m_opt
                improved_s2 = True
                best_ev = "prune" if c_opt.complexity() < prev_comp - 0.1 else "polish"

        if improved_s2:
            stagnant = 0
            gen += 1
            living = living.simplify()
            if best_ev == "prune":
                note = (
                    f"Story 2 pruned redundant symbolic term -> {living.to_symbolic_str()} "
                    f"(RMSE {full_m.dot_rmse:.4f})."
                )
            else:
                note = f"Story 2 refined whole-curve symbolic ODE -> RMSE {full_m.dot_rmse:.4f}."
            frames.append(_make_frame(gen, 2, n - 1, best_ev, note, living, full_m))
        else:
            stagnant += 1
            if stagnant >= cfg.story2_patience:
                break

    # Final converged Story 2 frame
    living = living.simplify()
    full_m = evaluate_prefix(living, taus, ys, comp_weight=cfg.comp_weight_s2, head_weight=0.15)
    _update_archive(archive, living, full_m)
    gen += 1
    frames.append(
        _make_frame(
            gen,
            2,
            n - 1,
            "done",
            (
                f"Converged! Final symbolic ODE: {living.to_symbolic_str()} "
                "(ready for Stage II fitting)."
            ),
            living,
            full_m,
        )
    )

    # Honest strict score-ordered ranking (best -> worst, never putting 0.31 RMSE above 0.01 RMSE!)
    all_cands = sorted(archive.values(), key=lambda c: c.score)
    ranked: list[SymbolicCandidate] = []
    if all_cands:
        best_rmse = all_cands[0].dot_rmse
        rmse_cap = max(0.16, best_rmse * 5.0 + 0.04)
        for c in all_cands:
            if len(ranked) >= 6:
                break
            if len(ranked) > 0 and c.dot_rmse > rmse_cap:
                continue
            ranked.append(c)

    return MorphResult(
        taus=taus,
        yn=ys,
        winner=living,
        winner_traj=full_m.traj,
        pareto_odes=ranked,
        frames=frames,
        story1_gens=story1_gens,
        story2_gens=gen - story1_gens,
    )


def evolve_from_gauge(
    gauge: GaugeSlice, cfg: MorphConfig | None = None
) -> MorphResult:
    """Run Two-Story Symbolic ODE Morphogenesis on a canonical GaugeSlice."""
    return evolve_curve_morphogenesis(gauge.tau, gauge.yn, cfg=cfg)
