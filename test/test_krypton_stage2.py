"""Tests for Krypton Stage II fitter, log-BIC+AICc T2L judge, Antimony export, and pipeline."""

from __future__ import annotations

import time

import numpy as np
import torch

from krypton.export import export_antimony
from krypton.stage2.fitting.fitter import fit_ast
from krypton.stage2.optimisation.judge import select_best
from krypton.grammar import Add, Affine, Concat, Exp, Leaf, Ln, Mul, Pow, Sqr, Wave
from krypton.legacy_v4.model import KryptonModel
from krypton.legacy_v4.pipeline import run_krypton
from krypton.stage1.preprocess.rail import build_rail
from krypton.stage1.preprocess.t2l import ride


def test_stage2_known_shapes_recovery_and_speed():
    t = np.linspace(0.0, 1.0, 24)
    cases = [
        ("exp", Exp(Leaf()), 1.0 + 3.0 * np.exp(-4.0 * t)),
        ("gaussian_bump", Exp(Affine(Sqr(Leaf()))), 0.5 + 2.0 * np.exp(-25.0 * (t - 0.45) ** 2)),
        ("logistic", Pow(Affine(Exp(Leaf()))), 1.0 / (1.0 + np.exp(-10.0 * (t - 0.5)))),
        ("damped_wave", Mul(Exp(Leaf()), Wave(Leaf())), np.exp(-2.0 * t) * np.sin(4.0 * np.pi * t + 0.4)),
        ("softplus", Ln(Affine(Exp(Leaf()))), np.log(1.0 + np.exp(10.0 * (t - 0.5)))),
        ("biexp", Add(Exp(Leaf()), Exp(Leaf())), np.exp(-8.0 * t) - np.exp(-1.5 * t)),
    ]

    t0 = time.perf_counter()
    for name, ast, y in cases:
        rail = build_rail(t, y, n=256)
        fit = fit_ast(ast, rail, n_starts=48, seed=0)
        assert fit.dot_rmse < 0.02, f"{name} failed to fit: dot_rmse={fit.dot_rmse:.4f}"
        ant = export_antimony(fit, rail, model_name=f"m_{name}")
        assert "model m_" in ant and "end" in ant and "nan" not in ant.lower() and "inf" not in ant.lower()
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"6 shapes took too long: {elapsed:.2f}s"


def test_stage2_asymmetric_repressilator_crushes_neon_ceiling():
    """Verify Krypton's asymmetric repressilator AST crushes Neon's 0.136 NRMSE ceiling!"""
    t = np.linspace(0.0, 500.0, 30)
    tau = t / 500.0
    # Synthetic growing asymmetric pulse train (4.1 cycles, rise < fall, floor-hugging!)
    y = 40.0 + 600.0 * (1.0 - 0.45 * np.exp(-4.0 * tau)) * np.exp(
        1.6 * np.sin(2 * np.pi * 4.1 * tau - 1.2) + 0.45 * np.sin(4 * np.pi * 4.1 * tau + 0.5)
    )
    rail = build_rail(t, y, n=256)
    tr = ride(rail)

    ast_wave = Wave(Leaf())
    ast_exp_wave = Add(Exp(Leaf()), Wave(Leaf()))  # Neon's best (0.136 ceiling)
    ast_repress = Mul(Affine(Exp(Leaf())), Exp(Add(Wave(Leaf()), Wave(Leaf()))))

    t0 = time.perf_counter()
    fits = [fit_ast(a, rail, n_starts=64, seed=1) for a in (ast_wave, ast_exp_wave, ast_repress)]
    elapsed = time.perf_counter() - t0
    ranked = select_best(fits, rail, tr)

    repress_fit = fits[2]
    assert repress_fit.dot_rmse < 0.04, f"Repressilator dot_rmse too high: {repress_fit.dot_rmse:.4f}"
    assert ranked[0].fit.ast == ast_repress, f"Judge picked {ranked[0].fit.ast.pretty()} over repressilator!"
    assert elapsed < 15.0, f"3 candidates incl. repressilator took {elapsed:.2f}s"

    ant = export_antimony(repress_fit, rail, model_name="repressilator")
    assert "Xexp_" in ant and "Ssin_" in ant and "Ccos_" in ant


def test_stage2_judge_parsimony_prefers_simpler_true_law():
    """On a clean exponential, BIC+AICc judge must prefer EXP(LEAF) over over-parameterized biexp/concat."""
    t = np.linspace(0.0, 1.0, 14)
    y = 2.0 + 5.0 * np.exp(-3.5 * t)
    rail = build_rail(t, y, n=256)
    tr = ride(rail)

    cands = [Leaf(), Exp(Leaf()), Add(Exp(Leaf()), Exp(Leaf())), Concat(Exp(Leaf()), Exp(Leaf()))]
    fits = [fit_ast(a, rail, n_starts=32, seed=0) for a in cands]
    ranked = select_best(fits, rail, tr)
    assert ranked[0].fit.ast == Exp(Leaf()), f"Expected Exp(Leaf), got {ranked[0].fit.ast.pretty()}"


def test_end_to_end_pipeline_smoke():
    torch.manual_seed(0)
    t = np.linspace(0.0, 10.0, 16)
    y = 1.0 + 4.0 * np.exp(-0.5 * t)
    model = KryptonModel(d_model=64, d_state=32, n_layers=2)
    out = run_krypton(t, y, model, beam_width=4, n_starts=16, extra_candidates=[Exp(Leaf())])
    assert out.best.fit.dot_rmse < 0.02
    assert len(out.predicted_charged_runes) >= 1
    assert "model krypton_model()" in out.antimony
