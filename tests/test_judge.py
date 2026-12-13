"""The judge never rejects the truth and rejects what rides differently."""

import numpy as np

from argon.fit import Fit
from argon.grammar.tree import LINE, Model
from argon.judge import make_judge, words_agree
from argon.series import from_arrays


def _box(t, y):
    s = from_arrays(t, y, "judge")
    return s, make_judge(s.tau, s.v)


def test_truth_scores_zero_and_is_accepted():
    t = np.linspace(0, 10, 20)
    s, j = _box(t, np.exp(-0.2 * t) * np.sin(2.1 * t))

    def truth(tau):
        tt = s.time(tau)
        return (np.exp(-0.2 * tt) * np.sin(2.1 * tt) - s.y0) / s.Y

    v = j.verdict(truth)
    assert v.gap < 1e-9 and v.accepted


def test_wrong_shape_is_rejected():
    t = np.linspace(0, 10, 20)
    s, j = _box(t, np.exp(-0.2 * t) * np.sin(2.1 * t))
    flat = Fit(Model((LINE,)), np.array([0.5, 0.0, 0.0, 1.0]), 0.0)  # the constant 0.5
    assert not j.verdict(flat).accepted


def test_every_dot_must_hold():
    """Moving one dot a lot fails the per-dot rule even when the whole-box gap is small."""
    t = np.linspace(0, 10, 30)
    s, j = _box(t, np.sin(0.6 * t))
    bent = j.v.copy()
    bent[15] += 0.3
    curve = lambda tau: np.interp(tau, j.tau, bent)  # noqa: E731
    assert j.worst_dot(curve(j.tau), np.ones(len(j.tau), bool)) > 1.0
    assert not j.verdict(curve).accepted


def test_word_slack_only_at_the_ends():
    assert words_agree("ABCD", "BCD")
    assert words_agree("BCDC", "ABCD")
    assert not words_agree("ABCDAB", "ABAB")
