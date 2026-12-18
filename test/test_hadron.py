"""Unit & invariant tests for Hadron v2 true 2D vector FK/IK physics & dot-by-dot survival."""

from __future__ import annotations

import numpy as np

from hadron.arena import sample_arena_batch
from hadron.evolve import (
    EvolutionConfig,
    build_ecosystem_object,
    run_evolution,
    survival_score_spine,
)
from hadron.gauge import make_gauge
from hadron.gauntlet import build_gauntlet
from hadron.neat import InnovationTracker, OrganismGenome, crossover_organism
from hadron.spine import N_IK_IN, N_STEER_IN, grow_from_gauge, grow_spine


def test_strict_causality_no_future_leakage() -> None:
    """Perturbing dots k+2..N-1 MUST NOT change anything grown up to target dot k+1."""
    tau = np.linspace(0.0, 1.0, 9)
    y_a = np.array([0.2, 0.35, 0.55, 0.72, 0.80, 0.70, 0.50, 0.30, 0.15])
    y_b = y_a.copy()
    y_b[6:] = np.array([0.99, 0.02, 0.98])

    # Clean steering reflex that tracks v_cross_r so it reaches dot 5 alive
    def steer_fn(x: list[float]) -> list[float]:
        return [float(np.tanh(2.5 * x[2] - 0.8 * x[8]))]

    def ik_fn(x: list[float]) -> list[float]:
        return [0.2 * x[2], 0.1, -1.0, 0.0]

    sp_a = grow_spine(tau, y_a, steer_fn, ik_fn, record_frames=True)
    sp_b = grow_spine(tau, y_b, steer_fn, ik_fn, record_frames=True)

    assert sp_a.dots_reached >= 5
    # Frames 0..4 correspond to growing toward dots 1..5 (dot 6 never seen yet!)
    for f_idx in range(5):
        fa = sp_a.frames[f_idx]
        fb = sp_b.frames[f_idx]
        assert fa.step_idx == fb.step_idx
        assert fa.reached == fb.reached
        assert len(fa.span_xs) == len(fb.span_xs)
        for sx_a, sx_b, sy_a, sy_b in zip(
            fa.span_xs, fb.span_xs, fa.span_ys, fb.span_ys, strict=True
        ):
            assert np.allclose(sx_a, sx_b, atol=1e-12)
            assert np.allclose(sy_a, sy_b, atol=1e-12)
        assert np.allclose(fa.ik_deltas, fb.ik_deltas, atol=1e-12)


def test_gen0_organisms_can_genuinely_miss_or_crash_and_die() -> None:
    """Random untrained steering policies genuinely miss dots or crash into y<0 and STOP."""
    tau = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    yn = np.array([0.5, 0.8, 0.2, 0.7, 0.1])

    # Wild hard-right steering policy must crash into floor or miss dot 1!
    sp_dead = grow_spine(
        tau,
        yn,
        steer_policy=lambda _: [-1.0],
        ik_policy=lambda _: [-0.8, 0.0, -1.0, -1.0],
    )
    assert not sp_dead.survived_all
    assert sp_dead.dots_reached < sp_dead.n_targets
    assert sp_dead.died_reason in {"floor_crash", "missed_gate", "ceil_crash", "stalled"}
    assert sp_dead.death_pt is not None
    # Trail must actually terminate where it died (not span the whole curve!)
    assert float(sp_dead.xs[-1]) < 0.99


def test_exact_gauge_dilation_invariance() -> None:
    """Positive dilation (t, y) -> (lam*t, mu*y) produces identical dimensionless trails."""
    rng = np.random.default_rng(13)
    tracker = InnovationTracker()
    org = OrganismGenome.create_minimal(1, tracker, rng)
    s_fn, i_fn = org.compile()

    t = np.array([0.0, 0.25, 0.6, 1.4, 3.0, 7.5])
    y = np.array([0.0, 3.1, 7.8, 6.2, 3.4, 0.9])

    sp1 = grow_from_gauge(make_gauge(t, y), s_fn, i_fn)
    sp2 = grow_from_gauge(make_gauge(t * 43.7, y * 0.0019), s_fn, i_fn)

    assert sp1.dots_reached == sp2.dots_reached
    assert np.allclose(sp1.xs, sp2.xs, atol=1e-12)
    assert np.allclose(sp1.ys, sp2.ys, atol=1e-12)


def test_strict_forward_time_and_pinned_ik_tail_bending() -> None:
    """Trail x-coords are strictly increasing and IK flexes tail while keeping joints pinned."""
    tau = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    yn = np.array([0.95, 0.45, 0.25, 0.15, 0.10])

    # Smooth tracking policy with strong IK coupling and no hinges
    sp = grow_spine(
        tau,
        yn,
        steer_policy=lambda x: [float(np.tanh(2.5 * x[2] - 0.7 * x[8]))],
        ik_policy=lambda _: [0.0, 0.6, -1.0, 0.0],
        record_frames=True,
    )
    assert sp.survived_all
    assert np.all(np.diff(sp.xs) > 0.0)
    # Pinned joints must stay exact after IK bending!
    assert np.allclose(sp.eval(tau), yn, atol=1e-9)
    # Tail joint 0 must have flexed when dot 2 bent the neck at joint 1!
    assert abs(sp.frames[1].ik_deltas[0]) > 1e-3


def test_neat_structural_growth_and_zero_ground_truth_survival_ranking() -> None:
    """NEAT starts at 0 hidden nodes, grows neurons, and survival prefers full survivors."""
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
    reloaded = OrganismGenome.from_dict(child.to_dict())
    s1, i1 = child.compile()
    s2, i2 = reloaded.compile()
    xs = rng.uniform(-1, 1, size=N_STEER_IN).tolist()
    xi = rng.uniform(-1, 1, size=N_IK_IN).tolist()
    assert np.allclose(s1(xs), s2(xs), atol=1e-4)
    assert np.allclose(i1(xi), i2(xi), atol=1e-4)

    tau = np.linspace(0.0, 1.0, 6)
    yn = np.array([0.2, 0.45, 0.7, 0.85, 0.6, 0.35])
    sp_good = grow_spine(
        tau,
        yn,
        steer_policy=lambda x: [float(np.tanh(3.0 * x[2] - 0.8 * x[8]))],
        ik_policy=lambda _: [0.1, 0.2, -1.0, 0.0],
    )
    sp_bad = grow_spine(
        tau,
        yn,
        steer_policy=lambda _: [-1.0],
        ik_policy=lambda _: [-0.9, 0.0, -1.0, -1.0],
    )
    assert sp_good.survived_all and not sp_bad.survived_all
    assert survival_score_spine(sp_good) > survival_score_spine(sp_bad) + 1.0


def test_gauntlet_and_mini_evolution_smoke() -> None:
    """End-to-end smoke test of arena, 6-test Gauntlet, zero-truth evolution, and studio HTML."""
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
    assert len(obj.champion_spine.frames) >= 1

    from hadron.visualize import build_evolution_studio_html

    html = build_evolution_studio_html(res["replay"])
    assert "__HADRON_REPLAY_JSON__" not in html
    assert "Hadron Evolution Studio" in html
