import numpy as np
import pytest

from argon.grammar.cost import piece_cost
from argon.grammar.normal import key, normal
from argon.grammar.tree import LINE, WAVE, Affine, Exp, Ln, Model, Pow, Prod, Sum

T = np.linspace(0.05, 1.0, 50)


def family_contains(big, small, seed=0):
    """Fit `big` to random members of `small`: exact fits mean small's family sits in big's."""
    from argon.fit import Hints, fit_model, starts

    rng = np.random.default_rng(seed)
    ms, mb = Model((small,)), Model((big,))
    worst = 0.0
    for p in starts(ms, rng, [Hints(1, 0, 1)], [], 3):
        y = ms(T, p)
        y = (y - y.min()) / np.ptp(y)
        rail = lambda t, y=y: np.interp(t, T, y)  # noqa: E731
        best = min(fit_model(mb, (T, y), rail, [Hints(1, 0, 1)], [], seed=k).rms for k in range(6))
        worst = max(worst, best)
    return worst < 1e-6


@pytest.mark.parametrize(
    "tree, cost",
    [
        (LINE, 2),
        (Exp(LINE), 3),
        (WAVE, 4),
        (Pow(LINE), 4),
        (Sum(Exp(LINE), Exp(LINE)), 5),
        (Prod(Exp(LINE), WAVE), 5),
        (Exp(Sum(WAVE, WAVE)), 8),
        (Exp(Affine(Exp(LINE))), 4),
    ],
)
def test_honest_cost(tree, cost):
    assert piece_cost(tree) == cost


@pytest.mark.parametrize(
    "tree, expected",
    [
        (Prod(Exp(LINE), Exp(LINE)), "exp(ε)"),  # N4
        (
            Prod(Exp(LINE), Exp(WAVE)),
            "prod(exp(wave),exp(ε))",
        ),  # N4 does not apply: a weight would be new
        (Ln(Exp(WAVE)), "wave"),  # N5
        (Ln(Prod(LINE, Exp(LINE))), "sum(ln(ε),ε)"),  # N6
        (Pow(Pow(LINE)), "pow(ε)"),  # N7
        (Sum(Sum(LINE, WAVE), LINE), "sum(wave,ε)"),  # N2, N3
        (Exp(Affine(LINE)), "exp(ε)"),  # N10
    ],
)
def test_normal_form_rules(tree, expected):
    assert key(normal(tree)) == expected


def test_log_of_product_maps_exactly():
    """N6 by explicit numbers: ln((a + b t) e^(c + d t)) = 1·ln(a + b t) + (c + d t)."""
    a, b, c, d = 0.7, 1.3, -0.4, 2.1
    before = Model((Ln(Prod(LINE, Exp(LINE))),))
    after = Model((normal(Ln(Prod(LINE, Exp(LINE)))),))
    assert str(after) == "ln∘ε + ε"
    y0 = before(T, np.array([0, 1, a, b, c, d]))
    y1 = after(T, np.array([0, 1, a, b, c, d, 1.0]))
    assert np.allclose(y0, y1)


@pytest.mark.parametrize(
    "tree", [Prod(Exp(LINE), Exp(LINE)), Sum(Sum(LINE, WAVE), LINE), Exp(Affine(LINE))]
)
def test_normal_form_keeps_the_family(tree):
    nf = normal(tree)
    assert family_contains(nf, tree) and family_contains(tree, nf)
