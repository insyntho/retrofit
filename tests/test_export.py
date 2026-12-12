"""The exported Antimony file simulates to the tree it came from."""

import numpy as np
import pytest

from argon.pipeline import run
from argon.series import from_arrays

pytest.importorskip("roadrunner")
pytest.importorskip("antimony")


@pytest.mark.parametrize(
    "name, t, f",
    [
        ("exp", np.linspace(0, 10, 12), lambda t: 3 * np.exp(-0.4 * t) + 0.5),
        ("hinge", np.linspace(0, 10, 14), lambda t: np.where(t < 5, 0.2 * t, np.exp(t / 2 - 2.5))),
    ],
)
def test_ant_simulates_to_the_tree(name, t, f):
    r = run(from_arrays(t, f(t), name), seconds=60)
    assert r.compression.answer is not None
    assert r.ant is not None and "' = " in r.ant  # rate rules, not an explicit formula
    assert r.ant_gap is not None and r.ant_gap < 0.005
