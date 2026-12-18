"""Unit & invariant tests for Hadron v4 Pure Evolutionary Two-Story Symbolic ODE Morphogenesis."""

from __future__ import annotations

import math

import numpy as np

from hadron.gauge import make_gauge
from hadron.gauntlet import build_gauntlet
from hadron.morph import MorphConfig, evolve_curve_morphogenesis, evolve_from_gauge
from hadron.ode_tree import (
    ExprNode,
    ODERegime,
    SymbolicOrganism,
    integrate_organism,
    simplify_expr,
)


def test_symbolic_ode_tree_simplify_and_parameter_free_export() -> None:
    """Open-ended GP trees simplify algebraic bloat and strip constants to k1, k2, ..."""
    # (0 + (1 * (-3.2 * y))) + (0 * t) -> -3.2 * y -> symbolic: -k1*y
    raw = ExprNode(
        "+",
        left=ExprNode(
            "+",
            left=ExprNode("const", val=0.0),
            right=ExprNode(
                "*",
                left=ExprNode("const", val=1.0),
                right=ExprNode(
                    "*", left=ExprNode("const", val=-3.2), right=ExprNode("var", var="y")
                ),
            ),
        ),
        right=ExprNode("*", left=ExprNode("const", val=0.0), right=ExprNode("var", var="t")),
    )
    simp = simplify_expr(raw)
    assert simp.size() == 3
    sym = simp.to_symbolic_str()
    assert "k1" in sym
    assert "3.2" not in sym

    # Round-trip JSON serialization
    org = SymbolicOrganism(regime=ODERegime(order=1, tree=simp))
    reloaded = SymbolicOrganism.from_dict(org.to_dict())
    assert reloaded.to_symbolic_str() == org.to_symbolic_str()


def test_rk4_exact_exponential_and_order2_oscillator() -> None:
    """Safe RK4 integrator solves Order-1 exponential and Order-2 damped oscillator accurately."""
    # y' = -3 * y, y(0) = 1 => y(t) = exp(-3t)
    tree_exp = ExprNode("*", left=ExprNode("const", val=-3.0), right=ExprNode("var", var="y"))
    org_exp = SymbolicOrganism(regime=ODERegime(order=1, tree=tree_exp))
    traj = integrate_organism(org_exp, 0.0, 1.0, 1.0)
    assert not traj.exploded
    assert abs(float(traj.eval(1.0)) - math.exp(-3.0)) < 1e-4

    # y'' = -2*y' - 25*(y - 0.5) => damped wave staying positive & bounded
    t1 = ExprNode("*", left=ExprNode("const", val=-2.0), right=ExprNode("var", var="dy"))
    t2 = ExprNode(
        "*",
        left=ExprNode("const", val=-25.0),
        right=ExprNode("-", left=ExprNode("var", var="y"), right=ExprNode("const", val=0.5)),
    )
    org_osc = SymbolicOrganism(
        regime=ODERegime(order=2, tree=ExprNode("+", left=t1, right=t2), v0=0.0)
    )
    traj2 = integrate_organism(org_osc, 0.0, 0.9, 1.0)
    assert not traj2.exploded
    assert traj2.y_min > 0.0


def test_big_bang_induction_follows_T0() -> None:
    """Starting at y'=0 on [P0, P1], evolution discovers straight trajectory T0 by induction."""
    tau = np.array([0.0, 1.0])
    yn = np.array([0.2, 0.85])
    res = evolve_curve_morphogenesis(tau, yn, MorphConfig(story2_max_gens=4, seed=7))
    assert res.frames[0].event == "big_bang"
    assert res.frames[0].ode_concrete.startswith("y' = 0")
    # By Gen 1, y'=c bends straight onto T0 and hits P1!
    assert abs(float(res.winner_traj.eval(1.0)) - 0.85) < 0.02
    assert res.winner.regime.tree.size() == 1


def test_strict_causality_story1_prefix() -> None:
    """Perturbing unseen future dots P_{k+2}..P_n MUST NOT change Story 1 frames up to P_{k+1}."""
    tau = np.array([0.0, 0.2, 0.45, 0.72, 1.0])
    y_a = np.array([1.0, 0.65, 0.42, 0.28, 0.18])
    y_b = y_a.copy()
    y_b[3:] = np.array([0.95, 0.05])

    cfg = MorphConfig(max_story1_gens_per_dot=3, story2_max_gens=2, mutations_per_gen=6, seed=11)
    res_a = evolve_curve_morphogenesis(tau, y_a, cfg)
    res_b = evolve_curve_morphogenesis(tau, y_b, cfg)

    # All Story 1 frames with active_k <= 2 (seeing only P0, P1, P2) MUST match bit-for-bit!
    fa = [f for f in res_a.frames if f.story == 1 and f.active_k <= 2]
    fb = [f for f in res_b.frames if f.story == 1 and f.active_k <= 2]
    assert len(fa) == len(fb) and len(fa) >= 2
    for a, b in zip(fa, fb, strict=True):
        assert a.ode_concrete == b.ode_concrete
        assert np.allclose(a.ys, b.ys, atol=1e-12)


def test_exact_gauge_dilation_invariance() -> None:
    """Positive dilation (t, y) -> (lam*t, mu*y) yields identical dimensionless morphogenesis."""
    t = np.array([0.0, 0.25, 0.6, 1.2, 2.0])
    y = np.exp(-1.5 * t)
    cfg = MorphConfig(max_story1_gens_per_dot=3, story2_max_gens=3, mutations_per_gen=6, seed=19)

    r1 = evolve_from_gauge(make_gauge(t, y, infer_origin=False), cfg)
    r2 = evolve_from_gauge(make_gauge(t * 73.1, y * 0.0042, infer_origin=False), cfg)

    assert r1.winner.to_symbolic_str() == r2.winner.to_symbolic_str()
    assert np.allclose(r1.winner_traj.ys, r2.winner_traj.ys, atol=1e-12)


def test_two_story_exp_discovery_and_pareto_export() -> None:
    """Two-Story morphogenesis runs Story 1 -> Story 2 on exp(-3t) and emits clean symbolic ODEs."""
    cases = build_gauntlet()
    exp_case = cases[0]
    cfg = MorphConfig(max_story1_gens_per_dot=5, story2_max_gens=8, mutations_per_gen=8, seed=42)
    res = evolve_from_gauge(exp_case.gauge, cfg)

    assert any(f.story == 1 for f in res.frames)
    assert any(f.story == 2 for f in res.frames)
    assert len(res.pareto_odes) >= 1
    assert res.winner_traj.y_min >= -0.02
    # Strictly single continuous ODEs (never piecewise [t <= ...] switches) & score-ordered
    for c in res.pareto_odes:
        assert "[t <=" not in c.symbolic_ode
    scores = [c.score for c in res.pareto_odes]
    assert scores == sorted(scores)

    # Reciprocal-power algebraic identity: (-5.0) / (y^-1) -> -5.0 * y
    recip = ExprNode(
        "/",
        left=ExprNode("const", val=-5.0),
        right=ExprNode("pow", left=ExprNode("var", var="y"), right=ExprNode("const", val=-1.0)),
    )
    assert simplify_expr(recip).to_symbolic_str() == "-k1*y"

    true_rmse = float(
        np.sqrt(np.mean((res.winner_traj.eval(exp_case.grid) - exp_case.y_true) ** 2))
    )
    assert true_rmse < 0.03
