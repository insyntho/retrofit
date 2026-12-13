"""Live recursive grammar sampler with stratified curriculum & degeneracy filtering."""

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


CURRICULUM_ARCHETYPES: list[Node] = [
    Leaf(),  # line
    Exp(Leaf()),  # exp
    Ln(Leaf()),  # log
    Pow(Leaf()),  # power
    Sqr(Leaf()),  # parabola
    Wave(Leaf()),  # wave
    Pow(Affine(Exp(Leaf()))),  # logistic
    Pow(Affine(Pow(Leaf()))),  # hill
    Ln(Affine(Exp(Leaf()))),  # softplus
    Exp(Affine(Sqr(Leaf()))),  # gaussian bump
    Pow(Sqr(Leaf())),  # lorentzian peak
    Add(Exp(Leaf()), Exp(Leaf())),  # biexponential
    Add(Leaf(), Exp(Leaf())),  # exp + line
    Add(Leaf(), Wave(Leaf())),  # line + wave
    Add(Exp(Leaf()), Wave(Leaf())),  # exp + wave
    Add(Wave(Leaf()), Wave(Leaf())),  # wave + wave
    Mul(Exp(Leaf()), Wave(Leaf())),  # damped / growing wave
    Mul(Pow(Leaf()), Exp(Leaf())),  # gamma / power*exp
    Exp(Affine(Wave(Leaf()))),  # symmetric pulse train
    Exp(Add(Wave(Leaf()), Wave(Leaf()))),  # asymmetric pulse train
    Mul(Affine(Exp(Leaf())), Exp(Affine(Wave(Leaf())))),  # growing symmetric pulse
    Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf())))),  # asymmetric repressilator!
    Concat(Leaf(), Leaf()),  # hinge / corner
    Concat(Leaf(), Exp(Leaf())),  # line then exp
    Concat(Leaf(), Wave(Leaf())),  # line then wave
    Concat(Exp(Leaf()), Exp(Leaf())),  # exp then exp
]


def sample_random_ast(rng: np.random.Generator, max_depth: int = 4, allow_concat: bool = True) -> Node:
    """Sample a random valid canonical AST directly from the 11-action grammar."""
    if allow_concat and rng.random() < 0.14:
        n_segs = 2 if rng.random() < 0.85 else 3
        segs = [sample_random_ast(rng, max_depth=min(max_depth, 3), allow_concat=False) for _ in range(n_segs)]
        node: Node = segs[-1]
        for s in reversed(segs[:-1]):
            node = Concat(s, node)
        return canonicalize(node)

    def _build(depth_left: int) -> Node:
        if depth_left <= 1 or rng.random() < 0.22:
            return Leaf()
        roll = rng.random()
        if roll < 0.62:
            chart = rng.choice(["EXP", "LN", "POW", "SQR", "WAVE"], p=[0.28, 0.14, 0.18, 0.12, 0.28])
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
        if op == "ADD":
            return Add(left, right)
        return Mul(left, right)

    for _ in range(30):
        raw = _build(max_depth)
        canon = canonicalize(raw)
        if not has_subsumed_pattern(canon) and canon.size() <= 14:
            return canon
    return Leaf()


def draw_param(rng: np.random.Generator, spec: ParamSpec) -> float:
    """Draw a well-conditioned parameter value strictly within [spec.lo, spec.hi]."""
    r = spec.role
    if r == "rate":
        mag = float(np.exp(rng.uniform(np.log(0.7), np.log(min(8.5, spec.hi)))))
        val = float(rng.choice([-1.0, 1.0]) * mag)
    elif r == "freq":
        hi_f = min(2.0 * np.pi * 10.0, spec.hi)
        lo_f = max(2.0 * np.pi * 0.6, spec.lo)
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
    """Draw n_knots across (0.05, 0.95) with minimum separation >= min_gap."""
    if n_knots == 1:
        return np.array([rng.uniform(0.06, 0.94)], dtype=np.float64)
    for _ in range(50):
        ks = np.sort(rng.uniform(0.06, 0.94, size=n_knots))
        if np.all(np.diff(ks) >= min_gap):
            return ks
    return np.linspace(0.2, 0.8, n_knots)


def _sample_dot_times(rng: np.random.Generator, n_dots: int) -> np.ndarray:
    """Draw 50% uniform interior times and 50% front-loaded (PK-like log-spaced) times."""
    if rng.random() < 0.5:
        # Front-loaded (log/beta-skewed) sampling matching real PK studies (Theoph/Indometh/Remifentanil)
        u = rng.beta(0.6, 2.2, size=n_dots - 2)
        interior = np.sort(np.clip(u, 0.01, 0.99))
    else:
        interior = np.sort(rng.uniform(0.02, 0.98, size=n_dots - 2))
    t_dots = np.concatenate([[0.0], interior, [1.0]])
    if np.any(np.diff(t_dots) < 1e-3):
        t_dots = np.linspace(0.0, 1.0, n_dots)
    return t_dots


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
    archetype_prob: float = 0.45,
    max_depth: int = 4,
    n_dots_range: tuple[int, int] = (8, 40),
    n_dense: int = 256,
) -> SampledCurve:
    """Sample a non-degenerate synthetic curve with exact dots and canonical action sequence."""
    t_dense = np.linspace(0.0, 1.0, n_dense)

    for _ in range(120):
        if ast is None:
            if rng.random() < archetype_prob:
                cand = canonicalize(CURRICULUM_ARCHETYPES[int(rng.integers(len(CURRICULUM_ARCHETYPES)))])
            else:
                cand = sample_random_ast(rng, max_depth=max_depth)
        else:
            cand = canonicalize(ast)

        specs = collect_param_specs(cand)
        theta = np.array([draw_param(rng, s) for s in specs], dtype=np.float64)

        # Harmonic (w, 2w) pairing 50% of the time on multi-WAVE trees (teaches asymmetric pulse trains!)
        freq_idx = [i for i, s in enumerate(specs) if s.role == "freq"]
        if len(freq_idx) >= 2 and rng.random() < 0.55:
            w0 = float(np.exp(rng.uniform(np.log(2.0 * np.pi * 1.0), np.log(2.0 * np.pi * 5.5))))
            theta[freq_idx[0]] = w0
            for h_i, fi in enumerate(freq_idx[1:], start=2):
                theta[fi] = float(h_i * w0 * rng.uniform(0.98, 1.02))

        knot_idx = [i for i, s in enumerate(specs) if s.role == "knot"]
        if knot_idx:
            ks = _draw_spaced_knots(rng, len(knot_idx), min_gap=0.12)
            for k_pos, k_val in zip(knot_idx, ks, strict=True):
                theta[k_pos] = k_val

        phi, sat = eval_basis_columns(cand, theta, t_dense, t_dense=t_dense)
        if sat or not np.all(np.isfinite(phi)):
            continue

        M = phi.shape[1]
        collapsed = False
        coefs = np.zeros(M, dtype=np.float64)
        coefs[0] = rng.uniform(-0.5, 0.5)
        for j in range(1, M):
            col_ptp = float(np.ptp(phi[:, j]))
            if col_ptp < 1e-4:
                collapsed = True
                break
            coefs[j] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0) / col_ptp)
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

        n_dots = int(rng.integers(n_dots_range[0], n_dots_range[1] + 1))
        t_dots = _sample_dot_times(rng, n_dots)

        phi_dots, _ = eval_basis_columns(cand, theta, t_dots, t_dense=t_dense)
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
    )
