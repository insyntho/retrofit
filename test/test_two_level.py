"""Two-level krypton: Level 1 runes, Level 2 shift-reduce rules, pipeline smoke."""

import numpy as np
import pytest

from krypton.grammar.normal_form import canonicalize
from krypton.stage1.inference.level1 import Level1, _spacing_at, growing_window
from krypton.stage1.inference.level2 import Move, ParseState, gold_moves, replay
from krypton.stage1.preprocess import N_SAMPLES, preprocess
from krypton.stage1.runes import charge_of
from krypton.stage1.tokens import N_TOKEN_FEATS, token_features, token_heads
from krypton.train.data import ARCHETYPES, LEAKED, draw_curve, knots_of


def test_growing_window_tiles_the_string():
    rng = np.random.default_rng(0)
    letters = rng.integers(1, 5, size=200)
    runs = growing_window(letters)
    assert runs[0][0] == 0 and runs[-1][1] == 200
    for (a0, a1, _), (b0, _, _) in zip(runs, runs[1:], strict=False):
        assert a1 == b0
    for i0, i1, name in runs:  # after the idk phase every sample has the window's letter
        assert all(letters[j] == name for j in range(min(i0 + 2, i1 - 1), i1))


def test_charge_is_read_at_the_head():
    up_then_down = np.array([0.0, 0.5, 1.0, 0.2, -0.4, -1.0])
    down_then_up = -up_then_down
    assert charge_of(up_then_down, 1.0) == "+1/2"
    assert charge_of(down_then_up, 1.0) == "-1/2"
    assert charge_of(np.array([0.1, 0.9, 0.3]), 1.0) == "+"
    assert charge_of(np.array([-0.1, -0.9]), 1.0) == "-"


def test_straight_string_is_one_epsilon():
    t = np.linspace(0, 1, 6)
    rail, tr = preprocess(t, 3 * t - 1)
    toks = Level1()(rail, tr)
    assert [r.name for r in toks] == ["ε"]


@pytest.mark.parametrize("seed", range(12))
def test_level1_output_is_a_clean_tiling(seed):
    sc = draw_curve(seed)
    rail, tr = preprocess(sc.t_dots, sc.y_dots)
    toks = Level1()(rail, tr)
    assert toks[0].i0 == 0 and toks[-1].i1 == N_SAMPLES
    for a, b in zip(toks, toks[1:], strict=False):
        assert a.i1 == b.i0
        assert not (a.letter == "ε" and b.letter == "ε")
        if b.eps_point_before:  # touching runes with identical letter+charge must have been merged
            assert (a.letter, a.charge) != (b.letter, b.charge)
    for r in toks:  # every surviving ε-interval is at least one dot spacing long (unless it's the whole string)
        if r.letter == "ε" and len(toks) > 1:
            assert r.t1 - r.t0 >= _spacing_at(rail.t_dots, 0.5 * (r.t0 + r.t1)) - 1e-9
        assert len(r.data["moment"]) == len(r)  # each rune carries its own slice


@pytest.mark.parametrize("seed", range(40))
def test_gold_moves_rebuild_the_true_tree(seed):
    sc = draw_curve(seed)
    rail, tr = preprocess(sc.t_dots, sc.y_dots)
    heads = token_heads(Level1()(rail, tr))
    moves = gold_moves(sc.ast, knots_of(sc), heads)
    if moves is None:
        pytest.skip("a piece got no rune")
    states, ok = replay(moves, heads)
    assert ok
    st = ParseState(len(heads), heads)
    for mv in moves:
        st.apply(mv)
    tree, knots = st.result()
    assert canonicalize(tree) == canonicalize(sc.ast)
    assert len(knots) == sc.ast.concat_count()
    assert moves.count(int(Move.SHIFT)) == len(heads)  # every rune is used exactly once


def test_level2_input_is_tokens_only():
    sc = draw_curve(3)
    rail, tr = preprocess(sc.t_dots, sc.y_dots)
    toks = Level1()(rail, tr)
    f = token_features(toks)
    assert f.shape == (len(toks), N_TOKEN_FEATS)  # one fixed-size row per rune, nothing per trace sample


def test_leaked_archetype_is_not_trained_on():
    assert all(canonicalize(a) != LEAKED for a in ARCHETYPES)


def test_pipeline_runs_with_an_untrained_builder():
    from krypton.pipeline import Models, predict, run
    from krypton.stage1.model.builder import Builder

    t = np.linspace(0, 10, 8)
    y = 5 * np.exp(-0.3 * t) + 1
    res = run(t, y, Models(None, Builder(32)), beam_width=2)
    assert res.ranked and np.isfinite(res.best.score)
    assert np.all(np.isfinite(predict(res, t)))
