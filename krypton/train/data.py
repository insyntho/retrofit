"""Synthetic training data for both levels. Every example comes from a curve whose formula we know.

Level 1 keeper labels: a letter run on the rail (built from the sparse dots) is "real" if the TRUE curve's trace
has the same letter (and isn't flat) within one dot spacing of that run. Label convention, stated: "flat" =
|true moment| < 2% of its peak; "within one dot spacing" because sparse dots can't place a rune any finer.

Level 2 teacher moves: the known formula, spelled as shift-reduce moves over the runes Level 1 actually
produced (inference/level2.gold_moves).

Leak guard: the "growing asymmetric pulse" archetype was added in v4.1 after looking at the repressilator
benchmark curve. It is dropped from training here.
"""

from __future__ import annotations

import numpy as np

from krypton.grammar.ast import Add, Affine, Exp, Leaf, Mul, Wave
from krypton.grammar.normal_form import canonicalize
from krypton.grammar.sampler import CURRICULUM_ARCHETYPES, sample_curve, sample_random_ast
from krypton.stage1.inference.level1 import Level1
from krypton.stage1.inference.level2 import gold_moves, replay
from krypton.stage1.preprocess import N_SAMPLES, build_rail, preprocess
from krypton.stage1.runes import letter_signs
from krypton.stage1.tokens import token_features, token_heads

LEAKED = canonicalize(Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf())))))
ARCHETYPES = [a for a in CURRICULUM_ARCHETYPES if canonicalize(a) != LEAKED]
MAX_TOKENS = 64
FLAT_LABEL = 0.02


def draw_curve(seed: int):
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        ast = ARCHETYPES[int(rng.integers(len(ARCHETYPES)))]
    else:
        ast = sample_random_ast(rng, max_depth=6)
    return sample_curve(rng, ast=ast, n_dense=N_SAMPLES)


def knots_of(sc) -> list[float]:
    from krypton.grammar.eval_ast import collect_param_specs

    specs = collect_param_specs(sc.ast)
    return sorted(float(sc.theta[i]) for i, s in enumerate(specs) if s.role == "knot")


def keeper_example(seed: int):
    """(features (R, 19), labels (R,)) for every raw letter run of one curve."""
    sc = draw_curve(seed)
    rail, tr = preprocess(sc.t_dots, sc.y_dots)
    runs, feats, _ = Level1().raw_runs(rail, tr)
    truth = build_rail(sc.t_dense, sc.y_dense, n=N_SAMPLES, y_span_override=float(np.ptp(sc.y_dots)))
    m_true = truth.kappa
    let_true = letter_signs(m_true, truth.s, truth.t_of_s, truth.t_dots, truth.theta)
    sig_true = np.abs(m_true) >= FLAT_LABEL * max(float(np.abs(m_true).max()), 1e-12)
    letter_idx = {"A": 1, "B": 2, "C": 3, "D": 4}
    labels = np.zeros(len(runs), dtype=np.float32)
    for k, r in enumerate(runs):
        # Sparse dots can't place a rune more precisely than one dot spacing, so the truth is searched within
        # +-1 local dot spacing of the run: real = the true curve has this letter (not flat) somewhere in there.
        tc = 0.5 * (r.t0 + r.t1)
        kk = int(np.clip(np.searchsorted(sc.t_dots, tc), 1, len(sc.t_dots) - 1))
        pad = float(sc.t_dots[kk] - sc.t_dots[kk - 1])
        win = (truth.t_of_s >= r.t0 - pad) & (truth.t_of_s <= r.t1 + pad)
        labels[k] = float(np.any((let_true == letter_idx[r.letter]) & sig_true & win))
    return feats, labels


def builder_example(seed: int, keeper) -> dict | None:
    """Rune tokens + teacher moves + per-step parser context for one curve. None if it can't be spelled."""
    sc = draw_curve(seed)
    rail, tr = preprocess(sc.t_dots, sc.y_dots)
    runes = Level1(keeper)(rail, tr)
    if len(runes) > MAX_TOKENS:
        return None
    heads = token_heads(runes)
    moves = gold_moves(sc.ast, knots_of(sc), heads)
    if moves is None:
        return None
    states, ok = replay(moves, heads)
    if not ok:
        return None
    T = len(runes)
    prev = [-1] + moves[:-1]
    return {
        "feats": token_features(runes),
        "moves": np.asarray(moves, np.int64),
        "prev": np.asarray(prev, np.int64),
        "last": np.asarray([s.pos - 1 if s.pos > 0 else -2 for s in states], np.int64),  # -2 = nothing yet
        "next": np.asarray([s.pos if s.pos < T else -1 for s in states], np.int64),  # -1 = end of list
        "lo": np.asarray([s.piece_start for s in states], np.int64),
        "hi": np.asarray([s.pos for s in states], np.int64),
        "state": np.stack([s.features() for s in states]),
        "tree": sc.ast.pretty(),
        "word": " ".join(r.name for r in runes),
    }
