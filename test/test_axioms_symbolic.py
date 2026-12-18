"""Symbolic axioms, G-invariance, grammar soundness, and Stage I isolation tests.

Verifies the foundational guarantees of Retrofit's Stage I architecture:
1. Strict AST import isolation: zero fitter/integrator/Stage-II imports inside
   ``lib/`` or ``src/flow/stage/symbolic/``.
2. Exact G = R_+ x R_+ gauge invariance of GaugeSlice, AnalogObject, depth-3
   Lyndon log-signatures, SaliencyReport, and WeakForm residuals.
3. Strict non-negativity (f* >= 0, lower >= 0) including the cubic-spline
   overshoot counterexample (0, 1), (1, 0), (2, 0), (3, 0).
4. Exact Chen's identity and depth-3 Lyndon Hall-bracket projection.
5. Completeness and dead-end freedom of G_norm (387 canonical ASTs) and exact
   parity between CPU ``valid_next_mask`` and GPU ``GrammarAutomaton``.
6. Weak-form zero-derivative annihilators, Valley-tube certification, and
   extrapolation-bifurcation detection.
7. Saliency NOT C^0 kink detection vs smooth non-monotone curves (Bateman/Gauss).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from lib.gauge import make_gauge
from lib.grammar import (
    BOS,
    EOS,
    EXP,
    HILL,
    LINE,
    LOG,
    LOGISTIC,
    OP_ADD2,
    OP_ATOM,
    POW,
    VOCAB_SIZE,
    WAVE,
    describe_ast,
    enumerate_all_valid_asts,
    is_valid_sequence,
    pad_sequence,
    valid_next_mask,
)
from lib.logsig import (
    chen_combine_d3,
    chunked_logsig_d3,
    object_path,
    path_signature_d3,
    signature_to_logsig_d3,
)
from lib.object_field import build_object
from lib.saliency import analyze_saliency
from lib.weak_form import (
    evaluate_weak_forms,
    has_certified_extremum,
    verify_and_group_candidates,
)
from src.model.helium.decoder import GrammarAutomaton

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_STAGE1_PREFIXES = (
    "scipy.optimize",
    "scipy.integrate",
    "lmfit",
    "src.flow.stage.numeric",
    "tellurium",
    "antimony",
)


def _collect_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            mods.add(base)
            for alias in node.names:
                if base:
                    mods.add(f"{base}.{alias.name}")
    return mods


def test_stage1_strict_import_isolation() -> None:
    """Stage I (lib/ and src/flow/stage/symbolic/) must NEVER import any fitter or Stage II."""
    stage1_dirs = [ROOT / "lib", ROOT / "src" / "flow" / "stage" / "symbolic"]
    checked = 0
    for directory in stage1_dirs:
        for py_file in sorted(directory.glob("*.py")):
            checked += 1
            imported = _collect_imported_modules(py_file)
            for mod in imported:
                for bad in FORBIDDEN_STAGE1_PREFIXES:
                    assert not (mod == bad or mod.startswith(f"{bad}.")), (
                        f"Forbidden Stage-II/fitter import {mod!r} in Stage I file {py_file}"
                    )
    assert checked >= 12


def test_axioms_and_gauge_invariance() -> None:
    """Axioms A1-A4 validation and exact G = R_+ x R_+ invariance across Stage I."""
    with pytest.raises(ValueError):
        make_gauge([-1.0, 0.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        make_gauge([0.0, 1.0, 2.0, 3.0], [1.0, -0.1, 1.0, 1.0])
    with pytest.raises(ValueError):
        make_gauge([0.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0])

    # Case I: t_0 > 0 inserts explicit (0, 0) anchor -> 24 + 1 = 25 effective dots
    t_case1 = np.linspace(0.5, 12.0, 24)
    y_case1 = 5.0 * (np.exp(-0.25 * t_case1) - np.exp(-1.1 * t_case1))
    g1 = make_gauge(t_case1, y_case1)
    assert g1.origin_anchored is True
    assert len(g1.t) == 25
    assert g1.tau[0] == 0.0 and g1.yn[0] == 0.0

    # Exact G-invariance under arbitrary positive scaling (alpha * t, beta * y)
    alpha, beta = 7.31, 412.5
    g1_scaled = make_gauge(alpha * t_case1, beta * y_case1)

    assert np.max(np.abs(g1.tau - g1_scaled.tau)) < 1e-14
    assert np.max(np.abs(g1.yn - g1_scaled.yn)) < 1e-14

    o1 = build_object(g1)
    o2 = build_object(g1_scaled)
    assert np.max(np.abs(o1.f - o2.f)) < 1e-10
    assert np.max(np.abs(o1.sigma - o2.sigma)) < 1e-10

    c1, gl1 = chunked_logsig_d3(object_path(o1), n_chunks=32)
    c2, gl2 = chunked_logsig_d3(object_path(o2), n_chunks=32)
    assert np.max(np.abs(c1 - c2)) < 1e-10
    assert np.max(np.abs(gl1 - gl2)) < 1e-10

    sal1 = analyze_saliency(g1, o1)
    sal2 = analyze_saliency(g1_scaled, o2)
    assert sal1.is_flat_null == sal2.is_flat_null
    assert sal1.best_null == sal2.best_null
    assert len(sal1.kink_taus) == len(sal2.kink_taus)

    wf1 = evaluate_weak_forms(o1)
    wf2 = evaluate_weak_forms(o2)
    for fam in wf1:
        assert abs(wf1[fam].residual - wf2[fam].residual) < 1e-9
        assert wf1[fam].compatible == wf2[fam].compatible


def test_strict_positivity_theorem1_counterexample() -> None:
    """Theorem 1 counterexample (0,1),(1,0),(2,0),(3,0) must stay strictly non-negative."""
    g = make_gauge([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
    obj = build_object(g)
    assert float(np.min(obj.f)) >= 0.0
    assert float(np.min(obj.lower)) >= 0.0
    assert obj.min_before_clip >= -1e-4
    # Flat zero tail stays flat (no Gibbs ringing)
    tail = obj.f[obj.grid >= 1.0 / 3.0 + 0.05]
    assert float(np.max(tail)) < 0.02


def test_chen_identity_and_lyndon_logsig() -> None:
    """Verify Chen's multiplicative identity and 14D Lyndon log-signature exactness."""
    t = np.linspace(0.0, 1.0, 65)
    path = np.column_stack([t, np.exp(-3.0 * t), 0.05 * (1.0 + np.sin(6.0 * t))])

    s_full = path_signature_d3(path)
    mid = 32
    s_left = path_signature_d3(path[: mid + 1])
    s_right = path_signature_d3(path[mid:])
    s_comb = chen_combine_d3(s_left, s_right)

    for a, b in zip(s_full, s_comb, strict=True):
        assert np.max(np.abs(a - b)) < 1e-13

    ls_full = signature_to_logsig_d3(*s_full)
    chunks, ls_glob = chunked_logsig_d3(path, n_chunks=16)
    assert chunks.shape == (16, 14)
    assert ls_glob.shape == (14,)
    assert np.max(np.abs(ls_full - ls_glob)) < 1e-12


def test_grammar_387_asts_and_gpu_dfa_exact_parity() -> None:
    """G_norm has 387 unique canonical ASTs and exact CPU/GPU DFA mask parity."""
    asts = enumerate_all_valid_asts()
    assert len(asts) == 387
    assert len(set(asts)) == 387

    dfa = GrammarAutomaton()
    for body in asts:
        assert is_valid_sequence(body)
        spec = describe_ast(body)
        assert spec.tokens == body
        assert spec.tree

        padded = pad_sequence(body)
        # Check CPU valid_next_mask vs GPU GrammarAutomaton at every decoding step
        prefix = [BOS]
        for step_tok in padded[1:]:
            cpu_mask = valid_next_mask(prefix)
            assert cpu_mask[step_tok], f"Legal token {step_tok} rejected for prefix {prefix}"
            if step_tok == EOS:
                break
            prefix.append(step_tok)

    # Full vectorized GPU DFA check across all 387 sequences simultaneously
    padded_all = torch.tensor([pad_sequence(b) for b in asts], dtype=torch.long)
    gpu_masks = dfa.sequence_valid_mask(padded_all[:, :-1]).numpy()
    for i, body in enumerate(asts):
        seq = pad_sequence(body)
        for t_idx in range(len(seq) - 1):
            cpu_m = valid_next_mask(seq[: t_idx + 1])
            assert np.array_equal(gpu_masks[i, t_idx], cpu_m), (
                f"DFA mismatch on AST {body} step {t_idx}"
            )
    assert gpu_masks.shape == (387, 5, VOCAB_SIZE)


def test_weak_forms_annihilators_and_bifurcation() -> None:
    """Zero-derivative weak forms vanish on clean atoms and detect extrapolative bifurcation."""
    tau = np.linspace(0.0, 1.0, 35)

    # Pure exponential decay: exp annihilator must vanish & be compatible
    g_exp = make_gauge(tau, np.exp(-3.0 * tau))
    obj_exp = build_object(g_exp)
    wf_exp = evaluate_weak_forms(obj_exp)
    assert wf_exp["exp"].compatible is True
    assert wf_exp["exp"].residual < 1e-2

    # Bateman non-monotone peak: certifies interior extremum -> rejects monotone atoms
    g_bat = make_gauge(tau[1:], np.exp(-2.0 * tau[1:]) - np.exp(-8.0 * tau[1:]))
    obj_bat = build_object(g_bat)
    assert has_certified_extremum(obj_bat) is True
    ver = verify_and_group_candidates(
        [
            ((OP_ATOM, EXP), 0.35),
            ((OP_ADD2, EXP, EXP), 0.35),
            ((OP_ATOM, LOGISTIC), 0.30),
        ],
        obj_bat,
    )
    # Monotone single exp and logistic must be rejected on a certified peak!
    rejected_trees = {r["tree"] for r in ver["rejected"]}
    assert "exp" in rejected_trees
    assert "logistic" in rejected_trees
    survivor_trees = {c["tree"] for c in ver["survivors"]}
    assert "exp + exp" in survivor_trees

    # Sparse monotone decay where EXP (bounded_exp), POW (algebraic_tail), and LOG (logarithmic)
    # can all sit inside the wide sparse Valley -> verify extrapolation_bifurcation flag works
    t_sparse = np.linspace(0.0, 1.0, 8)
    y_sparse = 0.25 + 0.75 * np.exp(-1.2 * t_sparse)
    obj_sparse = build_object(make_gauge(t_sparse, y_sparse))
    ver_bif = verify_and_group_candidates(
        [
            ((OP_ATOM, EXP), 0.30),
            ((OP_ATOM, POW), 0.30),
            ((OP_ATOM, LOG), 0.20),
            ((OP_ATOM, HILL), 0.20),
        ],
        obj_sparse,
    )
    assert len(ver_bif["survivors"]) >= 2
    assert ver_bif["extrapolation_bifurcation"] is True


def test_saliency_not_kink_vs_smooth_bateman() -> None:
    """NOT detects a sharp C^0 V-kink and emits zero false kinks on smooth Bateman."""
    t = np.linspace(0.0, 10.0, 35)

    # Sharp piecewise-linear tent / infusion-off switch at t=4.0 (tau=0.4)
    y_kink = np.where(t <= 4.0, 0.5 + 2.0 * t, 8.5 - 1.2 * (t - 4.0))
    g_kink = make_gauge(t, y_kink)
    sal_kink = analyze_saliency(g_kink, build_object(g_kink))
    assert len(sal_kink.kink_taus) >= 1
    assert any(abs(kt - 0.4) < 0.12 for kt in sal_kink.kink_taus)

    # Smooth Bateman curve (C^infinity) must NOT trigger a C^0 kink
    t_pos = np.linspace(0.25, 10.0, 24)
    y_bat = 10.0 * (np.exp(-0.25 * t_pos) - np.exp(-1.1 * t_pos))
    g_bat = make_gauge(t_pos, y_bat)
    sal_bat = analyze_saliency(g_bat, build_object(g_bat))
    assert len(sal_bat.kink_taus) == 0

    # Smooth wave must NOT be classified as flat null
    y_wave = 2.0 + np.sin(1.4 * t)
    g_wave = make_gauge(t, y_wave)
    sal_wave = analyze_saliency(g_wave, build_object(g_wave))
    assert sal_wave.is_flat_null is False
    assert describe_ast((OP_ATOM, WAVE)).must_be_monotone is False
    assert describe_ast((OP_ATOM, LINE)).autonomy == "autonomous_1d"
