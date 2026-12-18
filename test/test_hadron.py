"""Unit & invariant tests for Hadron causal FK/IK physics, NEAT growth, and ecosystem pruning."""

from __future__ import annotations

import numpy as np

from hadron.arena import sample_arena_batch
from hadron.evolve import (
    EvolutionConfig,
    build_ecosystem_object,
    run_evolution,
    unsupervised_slime_energy,
)
from hadron.gauge import make_gauge
from hadron.gauntlet import build_gauntlet
from hadron.neat import InnovationTracker, OrganismGenome, crossover_organism
from hadron.spine import N_HEAD_IN, N_IK_IN, bone_control_points, grow_from_gauge, grow_spine


def test_strict_causality_no_future_leakage() -> None:
    """Modifying dots k+2..N-1 MUST NOT change anything grown up to joint k+1."""
    rng = np.random.default_rng(7)
    tracker = InnovationTracker()
    org = OrganismGenome.create_minimal(1, tracker, rng)
    for _ in range(8):
        org.mutate(tracker, rng)
    head_fn, ik_fn = org.compile()

    tau = np.linspace(0.0, 1.0, 10)
    y_a = np.array([0.0, 0.25, 0.72, 0.95, 0.88, 0.65, 0.42, 0.22, 0.11, 0.05])
    y_b = y_a.copy()
    # Violently perturb future dots 6..9
    y_b[6:] = np.array([0.99, 0.01, 0.95, 0.0])

    sp_a = grow_spine(tau, y_a, head_fn, ik_fn, record_frames=True)
    sp_b = grow_spine(tau, y_b, head_fn, ik_fn, record_frames=True)

    # Frame idx 0..4 correspond to revealing dots 1..5 (dot 6 has NOT been seen yet!)
    for f_idx in range(5):
        fa = sp_a.frames[f_idx]
        fb = sp_b.frames[f_idx]
        assert fa.head_idx == fb.head_idx
        assert np.allclose(fa.ys, fb.ys, atol=1e-12)
        assert np.allclose(fa.theta_in, fb.theta_in, atol=1e-12)
        assert np.allclose(fa.theta_out, fb.theta_out, atol=1e-12)
        assert fa.hinged == fb.hinged
        assert np.allclose(fa.ik_deltas, fb.ik_deltas, atol=1e-12)


def test_exact_gauge_dilation_invariance() -> None:
    """Scaling physical units (t, y) -> (lam*t, mu*y) yields identical dimensionless spines."""
    rng = np.random.default_rng(13)
    tracker = InnovationTracker()
    org = OrganismGenome.create_minimal(1, tracker, rng)
    head_fn, ik_fn = org.compile()

    t = np.array([0.0, 0.25, 0.6, 1.4, 3.0, 7.5])
    y = np.array([0.0, 3.1, 7.8, 6.2, 3.4, 0.9])

    g1 = make_gauge(t, y)
    g2 = make_gauge(t * 43.7, y * 0.0019)

    sp1 = grow_from_gauge(g1, head_fn, ik_fn)
    sp2 = grow_from_gauge(g2, head_fn, ik_fn)

    grid = np.linspace(0.0, 1.0, 64)
    assert np.allclose(sp1.eval(grid), sp2.eval(grid), atol=1e-12)
    assert np.allclose(sp1.theta_out, sp2.theta_out, atol=1e-12)


def test_strict_forward_time_even_under_extreme_random_policies() -> None:
    """Every Bezier bone has x'(u) > 0 strictly, even on steep PK cliffs & wild weights."""
    # Steep Theoph-like irregular timestamps and vertical jumps
    tau = np.array([0.0, 0.011, 0.021, 0.041, 0.079, 0.20, 0.50, 1.0])
    yn = np.array([0.0, 0.21, 0.95, 1.00, 0.99, 0.72, 0.36, 0.11])
    grid = np.linspace(0.0, 1.0, 128)

    rng = np.random.default_rng(99)
    for _ in range(25):
        w_h = rng.normal(0.0, 3.0, size=(5, N_HEAD_IN))
        w_ik = rng.normal(0.0, 3.0, size=(3, N_IK_IN))

        def h_pol(x: list[float], w: np.ndarray = w_h) -> list[float]:
            return np.tanh(w @ np.asarray(x)).tolist()

        def ik_pol(x: list[float], w: np.ndarray = w_ik) -> list[float]:
            return np.tanh(w @ np.asarray(x)).tolist()

        sp = grow_spine(tau, yn, h_pol, ik_pol, allow_socket=False)
        for j in range(len(tau) - 1):
            x0, _, cx1, _, cx2, _, x1, _ = bone_control_points(
                float(sp.taus[j]),
                float(sp.y_joints[j]),
                float(sp.taus[j + 1]),
                float(sp.y_joints[j + 1]),
                float(sp.theta_out[j]),
                float(sp.theta_in[j + 1]),
                float(sp.alpha_out[j]),
                float(sp.alpha_in[j]),
            )
            assert x0 < cx1 < cx2 < x1
        vals = sp.eval(grid)
        assert np.all(np.isfinite(vals))
        # Rigid joints must stay pinned exactly on the dots!
        assert np.allclose(sp.eval(tau), yn, atol=1e-9)


def test_ik_tail_ripple_and_hinge_isolation() -> None:
    """Smooth head bend ripples IK down the tail; C0 hinge isolates the tail completely."""
    tau = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    yn = np.array([1.0, 0.8, 0.6, 0.1, 0.05])

    # Policy A: smooth elastic joint, strong IK coupling
    sp_smooth = grow_spine(
        tau,
        yn,
        head_policy=lambda _: [0.0, 0.2, -1.0, 0.0, -1.0],
        ik_policy=lambda _: [0.2, 0.0, -1.0],
        allow_socket=False,
        record_frames=True,
    )
    # When sharp drop hits at dot 3 (frame index 2), tail joints 0 and 1 must flex!
    frame_drop = sp_smooth.frames[2]
    assert abs(frame_drop.ik_deltas[2]) > 1e-3
    assert abs(frame_drop.ik_deltas[1]) > 1e-3
    assert abs(frame_drop.ik_deltas[0]) > 1e-3

    # Policy B: force C0 hinge at every joint -> zero IK ripple into tail!
    sp_hinged = grow_spine(
        tau,
        yn,
        head_policy=lambda _: [0.0, 0.0, 1.0, 0.0, -1.0],
        ik_policy=lambda _: [0.2, 0.0, -1.0],
        allow_socket=False,
        record_frames=True,
    )
    for fr in sp_hinged.frames[1:]:
        assert all(abs(d) == 0.0 for d in fr.ik_deltas)


def test_neat_structural_growth_and_serialization() -> None:
    """NEAT starts at 0 hidden nodes, grows hidden neurons via mutations, and round-trips JSON."""
    rng = np.random.default_rng(123)
    tracker = InnovationTracker()
    a = OrganismGenome.create_minimal(1, tracker, rng)
    b = OrganismGenome.create_minimal(2, tracker, rng)
    assert a.n_hidden == 0
    assert b.n_hidden == 0

    for _ in range(40):
        a.mutate(tracker, rng)
        b.mutate(tracker, rng)
    assert a.n_hidden > 0 or b.n_hidden > 0

    child = crossover_organism(a, b, 3, rng)
    raw = child.to_dict()
    reloaded = OrganismGenome.from_dict(raw)

    h1, ik1 = child.compile()
    h2, ik2 = reloaded.compile()
    x_h = rng.uniform(-1, 1, size=N_HEAD_IN).tolist()
    x_ik = rng.uniform(-1, 1, size=N_IK_IN).tolist()
    assert np.allclose(h1(x_h), h2(x_h), atol=1e-4)
    assert np.allclose(ik1(x_ik), ik2(x_ik), atol=1e-4)


def test_slime_mold_pruning_prefers_clean_noncrashing_spine() -> None:
    """Unsupervised slime-mold energy penalizes y < 0 crashes heavily."""
    tau = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    yn = np.array([1.0, 0.0, 0.0, 0.0])

    # Crashing smooth policy dives below y = 0 after (1/3, 0)
    sp_crash = grow_spine(
        tau,
        yn,
        head_policy=lambda _: [-0.8, 0.8, -1.0, 0.8, -1.0],
        ik_policy=lambda _: [0.4, 0.0, -1.0],
        allow_socket=False,
    )
    # Clean hinging policy lays flat on y = 0
    sp_clean = grow_spine(
        tau,
        yn,
        head_policy=lambda _: [1.0, -0.7, 1.0, -0.5, -1.0],
        ik_policy=lambda _: [0.0, 0.0, -1.0],
        allow_socket=False,
    )
    assert sp_crash.y_min < -0.02
    assert sp_clean.y_min >= -1e-9
    assert unsupervised_slime_energy(sp_clean) < unsupervised_slime_energy(sp_crash)


def test_gauntlet_and_mini_evolution_smoke() -> None:
    """End-to-end smoke test of arena, 6-test Gauntlet, evolution, and ecosystem inference."""
    cases = build_gauntlet()
    assert len(cases) == 6
    tracks = sample_arena_batch(np.random.default_rng(1), n_tracks=16)
    assert len(tracks) == 16

    cfg = EvolutionConfig(
        pop_size=16, n_gens=4, tracks_per_gen=8, val_tracks=8, n_workers=1, seed=5
    )
    res = run_evolution(cfg, verbose=False)
    assert len(res["gauntlet_report"]) == 6
    assert len(res["replay"]["snapshots"]) >= 2

    eco = [OrganismGenome.from_dict(o) for o in res["checkpoint"]["ecosystem"]]
    obj = build_ecosystem_object(cases[0].gauge, eco, cases[0].grid, record_champion_frames=True)
    assert np.all(obj.f >= 0.0)
    assert np.all(obj.lower <= obj.upper + 1e-9)
    assert len(obj.champion_spine.frames) == cases[0].gauge.n_total - 1

    from hadron.visualize import build_evolution_studio_html

    html = build_evolution_studio_html(res["replay"])
    assert "__HADRON_REPLAY_JSON__" not in html
    assert "Hadron Evolution Studio" in html
    assert "panel-evolve" in html and "panel-growth" in html and "panel-sandbox" in html

