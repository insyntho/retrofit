"""500K-ready stratified live grammar sampler: 13 density geometries x 5 rune/tree tiers.

No magic frequency caps (Nyquist-scaled to dot count n) and no hardcoded harmonic ratios.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
from krypton.grammar.compiler import ast_to_actions
from krypton.grammar.eval_ast import ParamSpec, collect_param_specs, eval_basis_columns
from krypton.grammar.normal_form import canonicalize, has_subsumed_pattern


@dataclass
class SampledCurve:
    ast: Node
    actions: list[int]
    t_dots: np.ndarray
    y_dots: np.ndarray
    t_dense: np.ndarray
    y_dense: np.ndarray
    theta: np.ndarray
    coefs: np.ndarray
    regime: str = ""


# All 14 dot-sampling density geometries (single, transitions, log-spaced PK, clusters, gaps)
SAMPLING_REGIMES: tuple[str, ...] = (
    "sparse",
    "uniform",
    "dense",
    "log_spaced_pk",
    "dense_to_sparse",
    "sparse_to_dense",
    "uniform_to_dense",
    "dense_to_uniform",
    "sparse_to_uniform",
    "uniform_to_sparse",
    "cluster_in_sparse",
    "cluster_in_uniform",
    "gap_in_dense",
    "ends_dense_mid_sparse",
)

# Tier 1-4 stratified archetypes (36 geometries covering all single runes, 2-rune pairs,
# 3-4 rune motifs, triexp, diauxie, overshoot-settle, delayed onset, and multi-mode waves)
CURRICULUM_ARCHETYPES: list[Node] = [
    # Tier 1: Single-rune primitives
    Leaf(),
    Exp(Leaf()),
    Ln(Leaf()),
    Pow(Leaf()),
    Sqr(Leaf()),
    # Tier 2: 2-rune inflections, extrema, corners, and ε-transitions
    Pow(Affine(Exp(Leaf()))),  # logistic (AB / CD)
    Pow(Affine(Pow(Leaf()))),  # hill (AB / CD)
    Ln(Affine(Exp(Leaf()))),  # softplus (εA / εB)
    Exp(Affine(Sqr(Leaf()))),  # gaussian bump (BC / DA)
    Pow(Sqr(Leaf())),  # lorentzian peak (BC / DA)
    Ln(Sqr(Leaf())),  # symmetric trough
    Concat(Leaf(), Leaf()),  # hinge / corner (ε⧺ε)
    Concat(Leaf(), Exp(Leaf())),  # εA / εD (MM proxy)
    Concat(Exp(Leaf()), Leaf()),  # Aε / Dε
    Concat(Exp(Leaf()), Exp(Leaf())),  # AC / AD / sharp infusion-washout
    Concat(Leaf(), Pow(Affine(Exp(Leaf())))),  # delayed onset (ε ⧺ logistic)
    # Tier 3: 3-rune, 4-rune & multi-compartment motifs
    Add(Exp(Leaf()), Exp(Leaf())),  # biexponential (2-compartment PK)
    Add(Add(Exp(Leaf()), Exp(Leaf())), Exp(Leaf())),  # triexponential (3-compartment PK, Remifentanil!)
    Add(Pow(Affine(Exp(Leaf()))), Pow(Affine(Exp(Leaf())))),  # diauxie (double logistic)
    Add(Leaf(), Exp(Leaf())),  # exp + line
    Mul(Pow(Leaf()), Exp(Leaf())),  # gamma / power*exp (BCD)
    Wave(Leaf()),  # steady cycle (ABCD)^r
    Exp(Affine(Wave(Leaf()))),  # floor-hugging peaked pulse train
    Ln(Wave(Leaf())),  # cusped trough wave
    # Tier 4: Multi-mode, modulated, overshoot-settle, multi-tone, chirp & switch waves
    Add(Leaf(), Wave(Leaf())),  # tilted/drifting wave
    Add(Exp(Leaf()), Wave(Leaf())),  # transient + wave
    Add(Exp(Leaf()), Mul(Exp(Leaf()), Wave(Leaf()))),  # overshoot then settle (step response!)
    Add(Wave(Leaf()), Wave(Leaf())),  # two-tone wave (independent w1, w2!)
    Mul(Exp(Leaf()), Wave(Leaf())),  # damped / growing wave
    Exp(Add(Wave(Leaf()), Wave(Leaf()))),  # asymmetric pulse train
    Mul(Affine(Exp(Leaf())), Exp(Affine(Wave(Leaf())))),  # growing/decaying pulse
    Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf())))),  # growing asymmetric pulse
    Wave(Exp(Leaf())),  # exponential chirp
    Wave(Ln(Leaf())),  # log-time chirp
    Concat(Leaf(), Wave(Leaf())),  # regime switch to wave
    Concat(Exp(Leaf()), Wave(Leaf())),  # transient switch to wave
]


def sample_random_ast(rng: np.random.Generator, max_depth: int = 6, allow_concat: bool = True) -> Node:
    """Sample a random valid canonical AST directly from the 11-action grammar (depths 1..max_depth)."""
    if allow_concat and rng.random() < 0.16:
        n_segs = 2 if rng.random() < 0.80 else 3
        segs = [
            sample_random_ast(rng, max_depth=min(max_depth, 3), allow_concat=False)
            for _ in range(n_segs)
        ]
        node: Node = segs[-1]
        for s in reversed(segs[:-1]):
            node = Concat(s, node)
        return canonicalize(node)

    def _build(depth_left: int) -> Node:
        if depth_left <= 1 or rng.random() < 0.25:
            return Leaf()
        roll = rng.random()
        if roll < 0.60:
            chart = rng.choice(["EXP", "LN", "POW", "SQR", "WAVE"], p=[0.26, 0.14, 0.18, 0.14, 0.28])
            child = _build(depth_left - 1)
            if not isinstance(child, (Leaf, Add, Affine)) and rng.random() < 0.45:
                child = Affine(child)
            if chart == "EXP":
                return Exp(child)
            if chart == "LN":
                return Ln(child)
            if chart == "POW":
                return Pow(child)
            if chart == "SQR":
                return Sqr(child)
            return Wave(child)
        op = "ADD" if rng.random() < 0.58 else "MUL"
        left = _build(depth_left - 1)
        right = _build(depth_left - 1)
        return Add(left, right) if op == "ADD" else Mul(left, right)

    for _ in range(30):
        raw = _build(max_depth)
        canon = canonicalize(raw)
        if not has_subsumed_pattern(canon) and canon.size() <= 18:
            return canon
    return Leaf()


def sample_dot_times(rng: np.random.Generator, regime: str | None = None) -> tuple[np.ndarray, str]:
    """Sample exact sorted dot times in [0, 1] across all 13 density geometries."""
    if regime is None:
        regime = SAMPLING_REGIMES[int(rng.integers(len(SAMPLING_REGIMES)))]

    def _clean(pts: np.ndarray, fallback_n: int) -> np.ndarray:
        interior = np.sort(np.clip(pts, 0.005, 0.995))
        t_all = np.concatenate([[0.0], interior, [1.0]])
        # Deduplicate points closer than 1e-3
        keep = [t_all[0]]
        for v in t_all[1:]:
            if v - keep[-1] >= 1e-3:
                keep.append(v)
        if keep[-1] < 1.0 - 1e-4:
            keep.append(1.0)
        if len(keep) < 3:
            return np.linspace(0.0, 1.0, max(fallback_n, 3))
        return np.asarray(keep, dtype=np.float64)

    if regime == "sparse":
        n = int(rng.integers(3, 11))  # includes ultra-sparse n = 3-4 dots!
        return _clean(rng.uniform(0.02, 0.98, size=max(n - 2, 1)), n), regime
    if regime == "log_spaced_pk":
        # Real PK schedule: 0, 0.25, 0.5, 1, 2, 4, 8, 12, 24h (geometric progression + jitter)
        n = int(rng.integers(8, 32))
        t_start = float(np.exp(rng.uniform(np.log(0.004), np.log(0.03))))
        grid = np.geomspace(t_start, 1.0, n - 1)[:-1]
        jitter = rng.uniform(0.85, 1.15, size=len(grid))
        return _clean(grid * jitter, n), regime
    if regime == "uniform":
        n = int(rng.integers(12, 31))
        grid = np.linspace(0.0, 1.0, n)[1:-1]
        jitter = rng.uniform(-0.3, 0.3, size=n - 2) / n
        return _clean(grid + jitter, n), regime
    if regime == "dense":
        n = int(rng.integers(30, 61))
        return _clean(rng.uniform(0.01, 0.99, size=n - 2), n), regime
    if regime == "dense_to_sparse":
        n = int(rng.integers(10, 46))
        return _clean(rng.beta(0.5, 2.5, size=n - 2), n), regime
    if regime == "sparse_to_dense":
        n = int(rng.integers(10, 46))
        return _clean(rng.beta(2.5, 0.5, size=n - 2), n), regime
    if regime == "uniform_to_dense":
        split = float(rng.uniform(0.35, 0.65))
        n1, n2 = int(rng.integers(4, 12)), int(rng.integers(14, 32))
        pts = np.concatenate([rng.uniform(0.01, split, n1), rng.uniform(split, 0.99, n2)])
        return _clean(pts, n1 + n2 + 2), regime
    if regime == "dense_to_uniform":
        split = float(rng.uniform(0.35, 0.65))
        n1, n2 = int(rng.integers(14, 32)), int(rng.integers(4, 12))
        pts = np.concatenate([rng.uniform(0.01, split, n1), rng.uniform(split, 0.99, n2)])
        return _clean(pts, n1 + n2 + 2), regime
    if regime == "sparse_to_uniform":
        split = float(rng.uniform(0.3, 0.6))
        n1, n2 = int(rng.integers(1, 4)), int(rng.integers(10, 24))
        pts = np.concatenate([rng.uniform(0.01, split, n1), rng.uniform(split, 0.99, n2)])
        return _clean(pts, n1 + n2 + 2), regime
    if regime == "uniform_to_sparse":
        split = float(rng.uniform(0.4, 0.7))
        n1, n2 = int(rng.integers(10, 24)), int(rng.integers(1, 4))
        pts = np.concatenate([rng.uniform(0.01, split, n1), rng.uniform(split, 0.99, n2)])
        return _clean(pts, n1 + n2 + 2), regime
    if regime == "cluster_in_sparse":
        n_cl = int(rng.integers(1, 4))
        centers = rng.uniform(0.12, 0.88, size=n_cl)
        parts = [rng.uniform(0.02, 0.98, size=int(rng.integers(2, 6)))]
        for c in centers:
            parts.append(rng.normal(c, rng.uniform(0.015, 0.04), size=int(rng.integers(4, 10))))
        return _clean(np.concatenate(parts), 16), regime
    if regime == "cluster_in_uniform":
        n_cl = int(rng.integers(1, 3))
        centers = rng.uniform(0.12, 0.88, size=n_cl)
        parts = [rng.uniform(0.02, 0.98, size=int(rng.integers(10, 20)))]
        for c in centers:
            parts.append(rng.normal(c, rng.uniform(0.015, 0.04), size=int(rng.integers(5, 12))))
        return _clean(np.concatenate(parts), 24), regime
    if regime == "gap_in_dense":
        gap_c = float(rng.uniform(0.25, 0.75))
        gap_w = float(rng.uniform(0.15, 0.35))
        n = int(rng.integers(25, 50))
        pts = rng.uniform(0.01, 0.99, size=n)
        pts = pts[np.abs(pts - gap_c) > 0.5 * gap_w]
        return _clean(pts, 18), regime
    # ends_dense_mid_sparse
    n = int(rng.integers(12, 42))
    return _clean(rng.beta(0.45, 0.45, size=n - 2), n), regime


def draw_param(rng: np.random.Generator, spec: ParamSpec, *, max_cycles: float = 10.0) -> float:
    """Draw a well-conditioned parameter value strictly within [spec.lo, spec.hi]."""
    r = spec.role
    if r == "rate":
        mag = float(np.exp(rng.uniform(np.log(0.7), np.log(min(9.0, spec.hi)))))
        val = float(rng.choice([-1.0, 1.0]) * mag)
    elif r == "freq":
        hi_f = min(2.0 * np.pi * max(max_cycles, 1.5), spec.hi)
        lo_f = max(2.0 * np.pi * 0.5, spec.lo)
        val = float(np.exp(rng.uniform(np.log(lo_f), np.log(hi_f))))
    elif r == "phase":
        val = float(rng.uniform(-np.pi, np.pi))
    elif r == "exp_r":
        choice = rng.choice(["neg", "frac", "gt1"], p=[0.38, 0.27, 0.35])
        if choice == "neg":
            val = float(-np.exp(rng.uniform(np.log(0.4), np.log(3.5))))
        elif choice == "frac":
            val = float(rng.uniform(0.2, 0.65))
        else:
            val = float(np.exp(rng.uniform(np.log(1.5), np.log(4.5))))
    elif r == "pos_delta":
        val = float(rng.uniform(-4.5, 0.2))
    elif r == "weight":
        mag = float(np.exp(rng.uniform(np.log(0.4), np.log(3.5))))
        val = float(rng.choice([-1.0, 1.0]) * mag)
    elif r == "shift":
        val = float(rng.uniform(-1.2, 1.2))
    elif r == "knot":
        val = float(rng.uniform(0.05, 0.95))
    else:
        lo_s = spec.lo if np.isfinite(spec.lo) else -10.0
        hi_s = spec.hi if np.isfinite(spec.hi) else 10.0
        val = float(rng.uniform(lo_s, hi_s))
    return float(np.clip(val, spec.lo, spec.hi))


def _draw_spaced_knots(rng: np.random.Generator, n_knots: int, min_gap: float = 0.12) -> np.ndarray:
    if n_knots == 1:
        return np.array([rng.uniform(0.06, 0.94)], dtype=np.float64)
    for _ in range(50):
        ks = np.sort(rng.uniform(0.06, 0.94, size=n_knots))
        if np.all(np.diff(ks) >= min_gap):
            return ks
    return np.linspace(0.2, 0.8, n_knots)


def _is_nearly_linear(t: np.ndarray, y: np.ndarray, tol: float = 1e-2) -> bool:
    ptp = float(np.ptp(y))
    if ptp < 1e-6:
        return True
    yn = (y - y.min()) / ptp
    A = np.column_stack([np.ones_like(t), t])
    c, *_ = np.linalg.lstsq(A, yn, rcond=None)
    resid = np.sqrt(np.mean((yn - A @ c) ** 2))
    return bool(resid < tol)


def sample_curve(
    rng: np.random.Generator,
    *,
    ast: Node | None = None,
    archetype_prob: float = 0.50,
    max_depth: int = 6,
    regime: str | None = None,
    n_dense: int = 256,
) -> SampledCurve:
    """Sample a non-degenerate synthetic curve across all 13 density geometries & 5 tiers."""
    t_dense = np.linspace(0.0, 1.0, n_dense)

    for _ in range(120):
        t_dots, chosen_regime = sample_dot_times(rng, regime=regime)
        # Nyquist-scaled physical cycle limit from the actual dot count n (zero magic cap!)
        nyq_cycles = max(1.5, min(0.4 * (len(t_dots) - 1), 16.0))

        if ast is None:
            if rng.random() < archetype_prob:
                cand = canonicalize(CURRICULUM_ARCHETYPES[int(rng.integers(len(CURRICULUM_ARCHETYPES)))])
            else:
                cand = sample_random_ast(rng, max_depth=max_depth)
        else:
            cand = canonicalize(ast)

        specs = collect_param_specs(cand)
        theta = np.array([draw_param(rng, s, max_cycles=nyq_cycles) for s in specs], dtype=np.float64)

        knot_idx = [i for i, s in enumerate(specs) if s.role == "knot"]
        if knot_idx:
            ks = _draw_spaced_knots(rng, len(knot_idx), min_gap=0.12)
            for k_pos, k_val in zip(knot_idx, ks, strict=True):
                theta[k_pos] = k_val

        # 25% of curves get edge-clipped (evaluated on a wider domain and cropped mid-feature!)
        if rng.random() < 0.25 and not isinstance(cand, Concat):
            w_lo = float(rng.uniform(0.0, 0.28))
            w_hi = float(rng.uniform(max(w_lo + 0.45, 0.72), 1.0))
            t_eval_dense = w_lo + (w_hi - w_lo) * t_dense
            t_eval_dots = w_lo + (w_hi - w_lo) * t_dots
        else:
            t_eval_dense = t_dense
            t_eval_dots = t_dots

        phi, sat = eval_basis_columns(cand, theta, t_eval_dense, t_dense=t_dense)
        if sat or not np.all(np.isfinite(phi)):
            continue

        M = phi.shape[1]
        collapsed = False
        coefs = np.zeros(M, dtype=np.float64)
        coefs[0] = rng.uniform(-0.5, 0.5)
        # 20% of multi-term curves get huge dynamic range (up to 50-100x, matching PK elimination tails!)
        high_dyn = M >= 3 and rng.random() < 0.20
        for j in range(1, M):
            col_ptp = float(np.ptp(phi[:, j]))
            if col_ptp < 1e-4:
                collapsed = True
                break
            mag = float(np.exp(rng.uniform(np.log(0.02), np.log(2.0)))) if high_dyn else float(rng.uniform(0.5, 2.0))
            coefs[j] = float(rng.choice([-1.0, 1.0]) * mag / col_ptp)
        if collapsed:
            continue

        y_dense = phi @ coefs
        if not np.all(np.isfinite(y_dense)):
            continue
        ptp = float(np.ptp(y_dense))
        if ptp < 1e-3:
            continue

        if not isinstance(cand, Leaf) and _is_nearly_linear(t_dense, y_dense, tol=1e-2):
            continue

        y_min = float(y_dense.min())
        y_dense_norm = (y_dense - y_min) / ptp

        phi_dots, _ = eval_basis_columns(cand, theta, t_eval_dots, t_dense=t_dense)
        y_dots = (phi_dots @ coefs - y_min) / ptp
        if not np.all(np.isfinite(y_dots)):
            continue

        return SampledCurve(
            ast=cand,
            actions=ast_to_actions(cand),
            t_dots=t_dots,
            y_dots=y_dots,
            t_dense=t_dense,
            y_dense=y_dense_norm,
            theta=theta,
            coefs=coefs,
            regime=chosen_regime,
        )

    t_dots = np.linspace(0.0, 1.0, 12)
    return SampledCurve(
        ast=Leaf(),
        actions=ast_to_actions(Leaf()),
        t_dots=t_dots,
        y_dots=t_dots.copy(),
        t_dense=t_dense,
        y_dense=t_dense.copy(),
        theta=np.zeros(0),
        coefs=np.array([0.0, 1.0]),
        regime="uniform",
    )
