import numpy as np
import pytest

from argon.letters import heading, read
from argon.rail import build_rail
from argon.t2l import ride
from argon.word import bridge, is_walk, repair


@pytest.mark.parametrize("seed", range(8))
def test_heading_recovered_from_trace(seed):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1, 15))
    t = (t - t[0]) / (t[-1] - t[0])
    y = np.sin(rng.uniform(2, 15) * t + rng.uniform(0, 6))
    r = build_rail(t, y)
    th = heading(ride(r))
    assert np.mean(np.sign(th) == np.sign(r.theta)) > 0.99
    assert abs(th[0] - r.theta[0]) < 0.02


def test_shortest_walks_are_unique_and_legal():
    for a in "ABCD":
        for b in "ABCD":
            w = a + "".join(bridge(a, b)) + b if a != b else a
            assert is_walk(w)
    assert bridge("B", "D") == ("C",)
    assert bridge("A", "D") == ("B", "C")
    assert repair("BD") == "BCD"


@pytest.mark.parametrize(
    "f, word",
    [
        (lambda t: np.exp(-4 * t), "D"),
        (lambda t: 1 / (1 + np.exp(-12 * (t - 0.5))), "AB"),
        (lambda t: np.sin(2 * np.pi * 2.25 * t), "BCDABCDAB"),
        (lambda t: t * np.exp(-6 * t), "BCD"),
    ],
)
def test_words_of_known_curves(f, word):
    t = np.linspace(0, 1, 60)
    assert read(ride(build_rail(t, f(t)))).word == word
