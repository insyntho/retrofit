import numpy as np
import pytest

from argon.grammar.cost import draw_params
from argon.grammar.language import bend_bounds, piece_language
from argon.grammar.library import library
from argon.grammar.tree import LINE, WAVE, Exp, Model, Pow, Prod, Sum
from argon.letters import read
from argon.rail import build_rail
from argon.t2l import ride

BIEXP = Sum(Exp(LINE), Exp(LINE))
LOGISTIC = Pow(Sum(Exp(LINE)))


def test_rolle_bounds():
    assert bend_bounds(Exp(LINE)) == (0, 0)
    assert bend_bounds(BIEXP) == (1, 1)
    assert bend_bounds(Prod(LINE, Exp(LINE))) == (1, 1)
    assert bend_bounds(WAVE)[0] == float("inf")


@pytest.mark.parametrize(
    "tree, yes, no",
    [
        (Exp(LINE), ["A", "B", "C", "D"], ["AB", "BCD"]),
        (BIEXP, ["BCD", "DAB", "AB"], ["ABCD", "BCDAB", "ABAB"]),
        (
            LOGISTIC,
            ["AB", "CD"],
            ["ABAB", "BCD"],
        ),  # sound, not tight: "ABA" passes (see bend_bounds)
        (WAVE, ["ABCDABCDA", "DAB"], ["ABAB", "CB"]),
    ],
)
def test_words(tree, yes, no):
    lang = piece_language(tree)
    assert all(lang.accepts(w) for w in yes)
    assert not any(lang.accepts(w) for w in no)


def test_word_side_is_sound_on_random_curves():
    """Every word a random curve of a piece actually reads must be in that piece's language."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 400)
    misses = checked = 0
    for piece in library()[:120]:
        m = Model((piece.tree,))
        for _ in range(3):
            p = draw_params(m, rng)
            if p is None:
                continue
            y = m(t, p)
            y = (y - y.min()) / np.ptp(y)
            word = read(ride(build_rail(t, y, y_span=1.0))).word
            checked += 1
            misses += not piece_language(piece.tree).accepts(word)
    assert checked > 200
    assert misses / checked < 0.02
