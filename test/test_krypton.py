"""Comprehensive unit & property tests for Krypton v3 (grammar, sense, S4D, Stack-GRU, beam)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from krypton.grammar import (
    Action,
    Add,
    Affine,
    Concat,
    Exp,
    Leaf,
    Ln,
    Mul,
    Pow,
    Sqr,
    Wave,
    actions_to_ast,
    ast_to_actions,
    canonicalize,
    has_subsumed_pattern,
    valid_action_mask,
)
from krypton.grammar.eval_ast import collect_param_specs, eval_basis_columns, solve_varpro
from krypton.grammar.sampler import CURRICULUM_ARCHETYPES, sample_curve, sample_random_ast
from krypton.legacy_v4.model import CausalS4DLayer, KryptonModel, beam_search
from krypton.legacy_v4.word import charged_rune_labels, diagnostic_word
from krypton.stage1.preprocess.rail import build_rail
from krypton.stage1.preprocess.t2l import dots_to_tensor


def test_grammar_normal_form_identities_and_preservations():
    # Exact collapses
    assert canonicalize(Add(Leaf(), Leaf())) == Leaf()
    assert canonicalize(Affine(Leaf())) == Leaf()
    assert canonicalize(Affine(Exp(Leaf()))) == Exp(Leaf())  # root AFFINE stripped
    assert canonicalize(Exp(Ln(Wave(Leaf())))) == Wave(Leaf())
    assert canonicalize(Ln(Exp(Wave(Leaf())))) == Wave(Leaf())
    assert canonicalize(Pow(Pow(Leaf()))) == Pow(Leaf())
    assert canonicalize(Sqr(Pow(Leaf()))) == Pow(Leaf())
    assert canonicalize(Pow(Exp(Wave(Leaf())))) == Exp(Affine(Wave(Leaf())))
    assert canonicalize(Sqr(Exp(Leaf()))) == Exp(Leaf())
    assert canonicalize(Ln(Pow(Leaf()))) == Ln(Leaf())
    assert canonicalize(Exp(Add(Wave(Leaf()), Ln(Leaf())))) == canonicalize(
        Mul(Pow(Leaf()), Exp(Affine(Wave(Leaf()))))
    )

    # Lorentzian peak & symmetric trough MUST be preserved!
    assert canonicalize(Pow(Sqr(Leaf()))) == Pow(Sqr(Leaf()))
    assert canonicalize(Ln(Sqr(Leaf()))) == Ln(Sqr(Leaf()))
    # Gaussian bump MUST be preserved!
    assert canonicalize(Exp(Affine(Sqr(Leaf())))) == Exp(Affine(Sqr(Leaf())))

    # Asymmetric repressilator MUST be canonical & non-subsumed!
    repress = Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf()))))
    assert canonicalize(repress) == repress
    assert not has_subsumed_pattern(repress)

    # Subsumed patterns flagged
    assert has_subsumed_pattern(Mul(Exp(Leaf()), Exp(Wave(Leaf()))))
    assert has_subsumed_pattern(Ln(Mul(Leaf(), Exp(Leaf()))))


def test_normal_form_idempotent_and_compiler_roundtrip():
    rng = np.random.default_rng(42)
    for node in CURRICULUM_ARCHETYPES + [sample_random_ast(rng, max_depth=4) for _ in range(80)]:
        c1 = canonicalize(node)
        c2 = canonicalize(c1)
        assert c1 == c2, f"Not idempotent: {c1.pretty()} vs {c2.pretty()}"
        acts = ast_to_actions(c1)
        assert acts[-1] == int(Action.DONE)
        assert actions_to_ast(acts) == c1


def test_evaluator_identifiability_and_domain_safety():
    t = np.linspace(0.0, 1.0, 64)
    td = np.linspace(0.0, 1.0, 256)

    # Root LEAF has 0 nonlinear params
    assert len(collect_param_specs(Leaf())) == 0

    # LEAF, AFFINE, ADD directly inside scaled EXP drop redundant additive constant
    assert len(collect_param_specs(Exp(Leaf()))) == 1  # only rate a, no +b
    # Gaussian bump: SQR(LEAF) has (a, b), AFFINE inside EXP drops +c (only weight w) -> 3 nonlinear params!
    assert len(collect_param_specs(Exp(Affine(Sqr(Leaf()))))) == 3
    # Asymmetric repressilator: EXP(LEAF) [1] + AFFINE [2] + 2*WAVE(LEAF) [4] + ADD inside EXP [2 weights, no +c] = 9
    repress = Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf()))))
    assert len(collect_param_specs(repress)) == 9

    from krypton.grammar.sampler import draw_param

    # Batched vs unbatched exact agreement + no NaNs on extreme LN/POW inputs
    rng = np.random.default_rng(7)
    for ast in [Ln(Leaf()), Pow(Sqr(Leaf())), Exp(Affine(Sqr(Leaf()))), repress, Concat(Leaf(), Wave(Leaf()))]:
        specs = collect_param_specs(ast)
        thetas = np.stack([[draw_param(rng, s) for s in specs] for _ in range(5)], axis=0)
        phi_b, _ = eval_basis_columns(ast, thetas, t, t_dense=td)
        assert np.all(np.isfinite(phi_b))
        for i in range(5):
            phi_1, _ = eval_basis_columns(ast, thetas[i], t, t_dense=td)
            np.testing.assert_allclose(phi_b[i], phi_1, atol=1e-11)
        c_b, yhat_b = solve_varpro(phi_b, np.sin(3 * t))
        assert c_b.shape == (5, phi_b.shape[2])
        assert np.all(np.isfinite(yhat_b))


def test_sensory_frontend_safe_normalization_and_duplicate_rejection():
    t = np.linspace(0.0, 1.0, 15)
    # Straight line: moment, sway, tension must stay near 0 (no float-noise blowup!)
    x_line, rail_line, _ = dots_to_tensor(t, 2.0 * t + 5.0, n=256)
    assert x_line.shape == (256, 5)
    assert np.all(np.isfinite(x_line))
    assert np.max(np.abs(x_line[:, 1])) < 1e-4  # moment
    assert np.max(np.abs(x_line[:, 2])) < 1e-2  # sway (degrees / 1e-3 floor -> ~6e-4, not +-1!)
    assert np.max(np.abs(x_line[:, 3])) < 1e-4  # tension
    assert diagnostic_word(rail_line) == "ε"

    # Duplicate times rejected
    with pytest.raises(ValueError):
        build_rail(np.array([0.0, 0.5, 0.5, 1.0]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_s4d_strict_causality():
    torch.manual_seed(0)
    layer = CausalS4DLayer(d_model=16, d_state=16, dropout=0.0)
    layer.eval()
    x1 = torch.randn(2, 64, 16)
    x2 = x1.clone()
    x2[:, 32:, :] = torch.randn(2, 32, 16)  # perturb future only
    y1 = layer(x1)
    y2 = layer(x2)
    assert torch.allclose(y1[:, :32, :], y2[:, :32, :], atol=1e-6), "CausalS4D leaked future!"


def test_model_forward_gradients_and_beam_search():
    torch.manual_seed(0)
    rng = np.random.default_rng(123)
    model = KryptonModel(d_model=128, d_state=64, n_layers=4)
    n_params = sum(p.numel() for p in model.parameters())
    assert 300_000 <= n_params <= 1_200_000, f"Unexpected param count: {n_params}"

    curves = [sample_curve(rng) for _ in range(4)]
    xs_list = []
    rune_list = []
    for c in curves:
        x_np, _, tr = dots_to_tensor(c.t_dots, c.y_dots)
        xs_list.append(torch.from_numpy(x_np))
        rune_list.append(torch.from_numpy(charged_rune_labels(tr)))
    xs = torch.stack(xs_list, dim=0)
    rune_targets = torch.stack(rune_list, dim=0)
    targets = [c.actions for c in curves]

    loss, acc = model.forward_loss(xs, targets, rune_targets=rune_targets)
    assert torch.isfinite(loss)
    loss.backward()
    # Verify gradients reach Local S4D, Charged-Rune Wrapper, Global Rune S4D, Bahdanau attn, Stack-GRU
    for name, p in model.named_parameters():
        if p.requires_grad and not name.startswith("knot_head"):
            assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad on {name}"

    # Beam search speed, validity, canonical action match, & training-state preservation
    model.train()
    t0 = time.perf_counter()
    results = beam_search(model, xs[0], beam_width=8, max_steps=20)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert model.training, "beam_search mutated model.training!"
    assert len(results) >= 1
    assert len({r.ast for r in results}) == len(results)
    for r in results:
        assert actions_to_ast(r.actions) == r.ast
    assert elapsed_ms < 1500.0, f"Beam search too slow on CPU: {elapsed_ms:.1f} ms"


def test_code_siege_regressions():
    # 1. Confluence: Exp(Ln(Pow(Leaf))) -> Pow(Leaf)
    assert canonicalize(Exp(Ln(Pow(Leaf())))) == Pow(Leaf())
    # 2. Unwrap Affine inside Add
    assert canonicalize(Add(Exp(Leaf()), Ln(Pow(Leaf())))) == canonicalize(Add(Exp(Leaf()), Ln(Leaf())))
    # 3. Sqr(Sqr(u)) -> Pow(Sqr(u)) (NOT Pow(u))
    assert canonicalize(Sqr(Sqr(Leaf()))) == Pow(Sqr(Leaf()))
    # 4. Validity mask rejects subsumed 2-EXP Mul and CONCAT-buried-in-ADD fallback
    m_sub = valid_action_mask([Mul(Exp(Leaf()), Wave(Leaf())), Exp(Leaf())])
    assert not m_sub[Action.MUL]
    m_fb = valid_action_mask([Concat(Leaf(), Concat(Leaf(), Leaf())), Leaf()], step=22, max_steps=24, max_concats=2)
    assert not m_fb[Action.ADD]

    # 5. Dense-grid CONCAT C0 gluing: y_dots must lie exactly on y_dense(t_dots)!
    rng = np.random.default_rng(99)
    for _ in range(10):
        c = sample_curve(rng, ast=Concat(Leaf(), Wave(Leaf())))
        y_interp = np.interp(c.t_dots, c.t_dense, c.y_dense)
        assert np.max(np.abs(c.y_dots - y_interp)) < 1e-3

    # 6. No dead shift params inside LN / POW; Wave(Exp(Leaf)) is unscaled (oscillates > sin(1))
    assert len(collect_param_specs(Ln(Leaf()))) == 2  # rate + pos_delta (no dead +b!)
    assert len(collect_param_specs(Pow(Leaf()))) == 3  # rate + pos_delta + exp_r
    assert len(collect_param_specs(Pow(Affine(Exp(Leaf()))))) == 4  # rate + weight + pos_delta + exp_r
    t = np.linspace(0.0, 1.0, 64)
    phi_we, _ = eval_basis_columns(Wave(Exp(Leaf())), np.array([3.0, 0.0]), t, t_dense=t)
    assert float(np.ptp(phi_we[:, 1])) > 1.5  # full oscillation, NOT trapped in (0, sin(1)]!

    # 7. float32 straight line must NOT blow up sway/tension
    y_f32 = (2.0 * np.linspace(0.0, 1.0, 15) + 5.0).astype(np.float32)
    x_f32, _, _ = dots_to_tensor(np.linspace(0.0, 1.0, 15), y_f32, n=256)
    assert np.max(np.abs(x_f32[:, 1:4])) < 0.05

    # 8. S4D ZOH pole-free & finite even at Re(A) = -1e-8, Im(A) = 0
    layer = CausalS4DLayer(d_model=4, d_state=4, dropout=0.0)
    with torch.no_grad():
        layer.log_a_real.fill_(float(np.log(1e-8)))
        layer.a_imag.zero_()
    k = layer._kernel(64)
    assert torch.all(torch.isfinite(k))

