"""How many numbers a shape really has.

A tree's parameter vector can be redundant (w·exp(a + b·t) has three numbers but only two
matter). The honest count is the generic rank of the Jacobian of the curve with respect to the
parameters: for an analytic family the rank is the same at almost every parameter point, and
it equals the dimension of the family of curves. We evaluate it at a few random parameter
points on a dense grid and take the maximum (rank can only drop on a measure-zero set).

This count is what the caps use: numbers <= n - 1 and fewer than the literal word.
"""

from __future__ import annotations

import numpy as np

from .tree import Model, Node

GRID = np.linspace(0.0, 1.0, 241)
TOL = 1e-7


def draw_params(model: Model, rng: np.random.Generator, tries: int = 200) -> np.ndarray | None:
    """Random parameters where the curve is finite and not flat on [0, 1]."""
    n = model.n_params
    for _ in range(tries):
        p = rng.normal(0.0, 1.0, n)
        if model.n_knots:
            p[2 : 2 + model.n_knots] = np.sort(rng.uniform(0.15, 0.85, model.n_knots))
            p[2 + model.n_knots : 2 + 2 * model.n_knots] = rng.uniform(0.5, 2.0, model.n_knots)
        y = model(GRID, p)
        if np.all(np.isfinite(y)) and np.ptp(y) > 1e-6 and np.abs(y).max() < 1e6:
            return p
    return None


def jacobian(model: Model, p: np.ndarray, t: np.ndarray = GRID, h: float = 1e-6) -> np.ndarray:
    J = np.empty((t.size, p.size))
    for j in range(p.size):
        e = np.zeros_like(p)
        e[j] = h * max(1.0, abs(p[j]))
        J[:, j] = (model(t, p + e) - model(t, p - e)) / (2 * e[j])
    return J


def generic_rank(model: Model, draws: int = 3, seed: int = 0) -> int:
    """Rows next to a knot are left out: a finite difference across a kink is not a derivative."""
    rng = np.random.default_rng(seed)
    best = 0
    for _ in range(draws):
        p = draw_params(model, rng)
        if p is None:
            continue
        knots = p[2 : 2 + model.n_knots]
        t = GRID[np.all(np.abs(GRID[:, None] - knots[None, :]) > 1e-3, axis=1)]
        J = jacobian(model, p, t)
        if not np.all(np.isfinite(J)):
            continue
        # A column the glue cancels exactly (a later piece's intercept) is pure rounding noise;
        # normalising it would turn the noise into a fake direction, so it is dropped first.
        norms = np.linalg.norm(J, axis=0)
        live = norms > 1e-6 * norms.max()
        sv = np.linalg.svd(J[:, live] / norms[live], compute_uv=False)
        best = max(best, int(np.sum(sv > TOL * sv[0])))
    return best


def piece_cost(piece: Node) -> int:
    return generic_rank(Model((piece,)))
