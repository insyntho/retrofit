"""Hadron Pure Dot-by-Dot Survival NEAT Evolution, Slime-Mold Ecosystem, & Replay Recorder.

ZERO ground-truth curve fitting: evolution NEVER sees ``y_true`` or hidden dots.
Organisms evolve strictly by surviving dot-to-dot across open space using 2D
vector steering + backward tail-bending IK:
- Reach each dot P_{k+1} alive inside its gate without slamming into y < 0
- Smooth low-jerk, low-fishtail steering so roundness emerges purely from inertia
- Protect the tail via backward IK flexing or C0 hinge breaks on sharp turns

The 6-test Gauntlet (hidden peaks, exp(-3t), zero-cliff, wave, Remifentanil) is
evaluated strictly ZERO-SHOT after evolution.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hadron.arena import ArenaTrack, sample_arena_batch
from hadron.baselines import evaluate_baselines
from hadron.gauge import GaugeSlice
from hadron.gauntlet import (
    GauntletCase,
    build_gauntlet,
    score_baselines_on_case,
    score_curve_on_case,
)
from hadron.neat import (
    InnovationTracker,
    OrganismGenome,
    Species,
    crossover_organism,
    organism_distance,
)
from hadron.spine import (
    GATE_RADIUS,
    IK_INPUT_NAMES,
    IK_OUTPUT_NAMES,
    STEER_INPUT_NAMES,
    STEER_OUTPUT_NAMES,
    SpineResult,
    grow_from_gauge,
    grow_spine,
)


def survival_score_spine(sp: SpineResult) -> float:
    """100% ground-truth-free dot-by-dot survival score for a single grown spine.

    Never touches any true underlying curve! Rewards:
    1. Surviving as many checkpoints ``P_1 .. P_{N-1}`` alive as possible
       (+ smooth partial progress toward the dot where it died)
    2. Bullseye precision + low steering jerk + zero fishtailing on reached spans
    3. Completing the full sequence alive without crashing into ``y < 0``
    """
    k_total = max(sp.n_targets, 1)
    progress = (sp.dots_reached + sp.partial_progress) / k_total

    qual_sum = 0.0
    for miss, jerk, infl in zip(
        sp.miss_errors, sp.span_jerks, sp.span_inflections, strict=True
    ):
        smooth_q = 0.52 / (1.0 + 0.16 * jerk + 0.45 * infl)
        bull_q = 0.48 / (1.0 + 22.0 * miss)
        qual_sum += smooth_q + bull_q
    mean_qual = qual_sum / k_total

    finish_bonus = 0.40 if sp.survived_all else 0.0
    hinge_cost = 0.24 * (sp.n_hinges / k_total)
    crash_cost = 0.25 * math.sqrt(max(sp.crash_l2, 0.0)) if sp.y_min < -1e-4 else 0.0

    return progress + mean_qual + finish_bonus - hinge_cost - crash_cost


def evaluate_organism_on_tracks(
    org: OrganismGenome,
    tracks: list[ArenaTrack],
    *,
    gate_radius: float = GATE_RADIUS,
) -> tuple[float, float]:
    """Evaluate organism strictly on dot-by-dot survival (ZERO ground-truth curve!).

    Returns ``(fitness, mean_completion_fraction)``.
    """
    steer_fn, ik_fn = org.compile()
    score_sum = 0.0
    comp_sum = 0.0

    for tr in tracks:
        sp = grow_spine(
            tr.tau,
            tr.yn,
            steer_fn,
            ik_fn,
            origin_anchored=tr.origin_anchored,
            gate_radius=gate_radius,
            record_frames=False,
        )
        score_sum += survival_score_spine(sp)
        comp_sum += sp.dots_reached / max(sp.n_targets, 1)

    n_tr = max(len(tracks), 1)
    mean_score = score_sum / n_tr
    mean_comp = comp_sum / n_tr
    # Tiny parsimony pressure so sprouted hidden neurons earn their keep.
    mean_score -= 0.00015 * org.n_hidden + 0.00001 * org.n_enabled_conns
    return mean_score, mean_comp


def _eval_worker_chunk(
    args: tuple[list[OrganismGenome], list[ArenaTrack], float],
) -> list[tuple[int, float, float]]:
    orgs, tracks, gate_radius = args
    out: list[tuple[int, float, float]] = []
    for org in orgs:
        fit, comp = evaluate_organism_on_tracks(org, tracks, gate_radius=gate_radius)
        out.append((org.genome_id, fit, comp))
    return out


def unsupervised_slime_energy(sp: SpineResult) -> float:
    """Purely geometric self-energy used for live slime-mold pruning at inference time."""
    unreached = 1.0 - (sp.dots_reached / max(sp.n_targets, 1))
    crash = 10.0 * math.sqrt(max(sp.crash_l2, 0.0)) + 4.0 * max(0.0, -sp.y_min)
    mean_miss = float(np.mean(sp.miss_errors)) if sp.miss_errors else 0.25
    mean_jerk = float(np.mean(sp.span_jerks)) if sp.span_jerks else 5.0
    return (
        6.0 * unreached
        + crash
        + 4.5 * mean_miss
        + 0.06 * mean_jerk
        + 0.12 * sp.total_inflections
        + 0.22 * sp.n_hinges
    )


@dataclass
class EcosystemObject:
    """Hadron Analog Object + non-Gaussian Valley built from surviving vector species."""

    grid: np.ndarray
    f: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    sigma: np.ndarray
    species_spines: list[SpineResult]
    species_weights: np.ndarray
    species_energies: np.ndarray
    champion_spine: SpineResult


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    nz = weights > 1e-9
    vals = values[nz] if bool(np.any(nz)) else values
    wts = weights[nz] if bool(np.any(nz)) else np.ones(values.shape[0], dtype=np.float64)
    g_cnt = vals.shape[1]
    out = np.empty(g_cnt, dtype=np.float64)
    for g in range(g_cnt):
        col = vals[:, g]
        order = np.argsort(col)
        sc = col[order]
        sw = wts[order]
        cdf = np.cumsum(sw)
        cdf = (cdf - 0.5 * sw) / max(float(cdf[-1]), 1e-12)
        out[g] = float(np.interp(q, cdf, sc))
    return out


def build_ecosystem_object(
    gauge: GaugeSlice,
    ecosystem: list[OrganismGenome],
    grid: np.ndarray,
    *,
    beta: float = 6.0,
    gate_radius: float = GATE_RADIUS,
    record_champion_frames: bool = False,
) -> EcosystemObject:
    """Grow all surviving NEAT species dot-by-dot on ``gauge``, prune dead/ringing shoots, fuse."""
    spines: list[SpineResult] = []
    energies: list[float] = []
    curves_raw: list[np.ndarray] = []

    for org in ecosystem:
        steer_fn, ik_fn = org.compile()
        sp = grow_from_gauge(
            gauge, steer_fn, ik_fn, gate_radius=gate_radius, record_frames=False
        )
        spines.append(sp)
        energies.append(unsupervised_slime_energy(sp))
        curves_raw.append(sp.eval(grid, clamp_nonneg=True))

    e_arr = np.asarray(energies, dtype=np.float64)
    alive_mask = np.array([sp.survived_all for sp in spines], dtype=bool)
    if bool(np.any(alive_mask)):
        # Dead organisms that crashed/missed mid-graph are strictly pruned from the Valley!
        e_min = float(np.min(e_arr[alive_mask]))
        logits = np.clip(-beta * (e_arr - e_min), -40.0, 0.0)
        w = np.where(alive_mask, np.exp(logits), 0.0)
    else:
        e_min = float(np.min(e_arr))
        logits = np.clip(-beta * (e_arr - e_min), -40.0, 0.0)
        w = np.exp(logits)
    w_sum = float(np.sum(w))
    w = w / w_sum if w_sum > 1e-12 else np.full(len(ecosystem), 1.0 / len(ecosystem))

    best_idx = int(np.argmax(w))
    champ = spines[best_idx]
    if record_champion_frames:
        s_fn, i_fn = ecosystem[best_idx].compile()
        champ = grow_from_gauge(
            gauge, s_fn, i_fn, gate_radius=gate_radius, record_frames=True
        )
        spines[best_idx] = champ

    mat = np.stack(curves_raw, axis=0)
    f_cons = np.sum(w[:, None] * mat, axis=0)
    var = np.sum(w[:, None] * ((mat - f_cons[None, :]) ** 2), axis=0)
    sigma = np.sqrt(np.maximum(var, 0.0))
    lower = np.maximum(_weighted_quantile(mat, w, 0.05), 0.0)
    upper = np.maximum(_weighted_quantile(mat, w, 0.95), f_cons)

    return EcosystemObject(
        grid=grid,
        f=np.maximum(f_cons, 0.0),
        lower=lower,
        upper=upper,
        sigma=sigma,
        species_spines=spines,
        species_weights=w,
        species_energies=e_arr,
        champion_spine=champ,
    )


def select_ecosystem(
    population: list[OrganismGenome],
    species_list: list[Species],
    *,
    max_members: int = 16,
) -> list[OrganismGenome]:
    chosen: list[OrganismGenome] = []
    seen: set[int] = set()
    active_species = [sp for sp in species_list if sp.members]
    active_species.sort(key=lambda s: max(m.fitness for m in s.members), reverse=True)
    for sp in active_species:
        best_m = max(sp.members, key=lambda m: m.fitness)
        if best_m.genome_id not in seen:
            chosen.append(best_m)
            seen.add(best_m.genome_id)
        if len(chosen) >= max_members:
            return chosen
    for org in sorted(population, key=lambda m: m.fitness, reverse=True):
        if org.genome_id not in seen:
            chosen.append(org)
            seen.add(org.genome_id)
        if len(chosen) >= max_members:
            break
    return chosen


def _subsample_trail(
    xs: np.ndarray, ys: np.ndarray, max_pts: int = 44
) -> tuple[list[float], list[float]]:
    if xs.size <= max_pts:
        return [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]
    idx = np.unique(np.round(np.linspace(0, xs.size - 1, max_pts)).astype(np.int64))
    return [round(float(xs[i]), 4) for i in idx], [round(float(ys[i]), 4) for i in idx]


def _record_generation_snapshot(
    gen: int,
    val_fit: float,
    val_comp: float,
    population: list[OrganismGenome],
    species_list: list[Species],
    gauntlet: list[GauntletCase],
    *,
    max_swarm_render: int = 32,
    grid_render: np.ndarray,
) -> dict[str, Any]:
    """Record actual grown trails (stopping where dead organisms died!) across the Gauntlet."""
    ranked = sorted(population, key=lambda o: o.fitness, reverse=True)
    champ = ranked[0]
    ecosystem = select_ecosystem(population, species_list, max_members=14)

    if len(ranked) <= max_swarm_render:
        swarm_orgs = ranked
    else:
        idxs = np.unique(
            np.round(np.linspace(0, len(ranked) - 1, max_swarm_render)).astype(np.int64)
        )
        swarm_orgs = [ranked[int(i)] for i in idxs]

    curves_snap: dict[str, Any] = {}
    for case in gauntlet:
        swarm_paths: list[dict[str, Any]] = []
        for org in swarm_orgs:
            s_fn, i_fn = org.compile()
            sp = grow_from_gauge(case.gauge, s_fn, i_fn, record_frames=False)
            tx, ty = _subsample_trail(sp.xs, sp.ys, max_pts=48)
            swarm_paths.append(
                {
                    "id": org.genome_id,
                    "sp": org.species_id,
                    "fit": round(org.fitness, 4),
                    "x": tx,
                    "y": ty,
                    "reached": sp.dots_reached,
                    "total": sp.n_targets,
                    "survived": sp.survived_all,
                    "died": sp.died_reason,
                    "death_pt": (
                        [round(sp.death_pt[0], 4), round(sp.death_pt[1], 4)]
                        if sp.death_pt is not None
                        else None
                    ),
                    "hinges": [int(j) for j, h in enumerate(sp.hinged) if h],
                }
            )

        eco_obj = build_ecosystem_object(
            case.gauge, ecosystem, grid_render, record_champion_frames=False
        )
        n_alive_eco = sum(1 for sp in eco_obj.species_spines if sp.survived_all)
        curves_snap[case.id] = {
            "swarm": swarm_paths,
            "consensus": [round(float(v), 4) for v in eco_obj.f],
            "lower": [round(float(v), 4) for v in eco_obj.lower],
            "upper": [round(float(v), 4) for v in eco_obj.upper],
            "eco_survived": n_alive_eco,
            "eco_total": len(eco_obj.species_spines),
            "champ_x": swarm_paths[0]["x"],
            "champ_y": swarm_paths[0]["y"],
            "champ_survived": swarm_paths[0]["survived"],
            "champ_reached": swarm_paths[0]["reached"],
            "champ_hinges": swarm_paths[0]["hinges"],
        }

    return {
        "gen": gen,
        "best_fit": round(float(val_fit), 5),
        "val_comp": round(float(val_comp), 4),
        "med_fit": round(float(np.median([o.fitness for o in ranked])), 5),
        "n_species": len([s for s in species_list if s.members]),
        "champ_hidden": champ.n_hidden,
        "champ_conns": champ.n_enabled_conns,
        "mean_hidden": round(float(np.mean([o.n_hidden for o in population])), 2),
        "champion_brain": champ.to_dict(),
        "curves": curves_snap,
    }


def _snapshot_schedule(n_gens: int) -> set[int]:
    pts = {0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 95, 120, 150, n_gens - 1}
    step = max(15, n_gens // 14)
    for g in range(0, n_gens, step):
        pts.add(g)
    return {g for g in pts if 0 <= g < n_gens}


@dataclass
class EvolutionConfig:
    """Hyperparameters for Hadron Dot-by-Dot Survival NEAT Evolution."""

    pop_size: int = 160
    n_gens: int = 160
    tracks_per_gen: int = 24
    val_tracks: int = 32
    target_species: int = 10
    compat_thresh: float = 1.6
    elitism_per_species: int = 2
    survival_frac: float = 0.35
    crossover_rate: float = 0.72
    stagnation_limit: int = 28
    seed: int = 42
    n_workers: int = 4


def run_evolution(
    cfg: EvolutionConfig,
    *,
    checkpoint_out: Path | None = None,
    replay_out: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run pure dot-by-dot survival NEAT evolution from 0 hidden neurons."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    tracker = InnovationTracker(start_innov=1)
    next_genome_id = 1
    next_species_id = 1

    population: list[OrganismGenome] = []
    for _ in range(cfg.pop_size):
        population.append(OrganismGenome.create_minimal(next_genome_id, tracker, rng))
        next_genome_id += 1

    species_list: list[Species] = []
    compat_thresh = cfg.compat_thresh

    gauntlet = build_gauntlet()
    grid_render = np.linspace(0.0, 1.0, 96, dtype=np.float64)
    snap_gens = _snapshot_schedule(cfg.n_gens)

    val_rng = np.random.default_rng(cfg.seed + 9999)
    val_arena = sample_arena_batch(val_rng, n_tracks=cfg.val_tracks)

    core_rng = np.random.default_rng(cfg.seed + 500)
    n_core = max(8, (cfg.tracks_per_gen * 3) // 4)
    n_rot = max(4, cfg.tracks_per_gen - n_core)
    core_tracks = sample_arena_batch(core_rng, n_tracks=n_core)
    rot_tracks = sample_arena_batch(np.random.default_rng(cfg.seed + 1000), n_tracks=n_rot)

    history: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    best_ever: OrganismGenome | None = None
    best_ever_val_fit: float = -1e9
    best_ever_ecosystem: list[OrganismGenome] = []

    use_pool = cfg.n_workers > 1
    pool = ProcessPoolExecutor(max_workers=cfg.n_workers) if use_pool else None

    try:
        for gen in range(cfg.n_gens):
            if gen > 0 and gen % 4 == 0:
                rot_tracks = sample_arena_batch(
                    np.random.default_rng(cfg.seed + 1000 + gen), n_tracks=n_rot
                )
            eval_tracks = core_tracks + rot_tracks

            if pool is not None:
                chunk_sz = max(1, (len(population) + cfg.n_workers - 1) // cfg.n_workers)
                chunks = [
                    (population[i : i + chunk_sz], eval_tracks, GATE_RADIUS)
                    for i in range(0, len(population), chunk_sz)
                ]
                fit_map: dict[int, float] = {}
                comp_map: dict[int, float] = {}
                for chunk_res in pool.map(_eval_worker_chunk, chunks):
                    for gid, fit, comp in chunk_res:
                        fit_map[gid] = fit
                        comp_map[gid] = comp
                for org in population:
                    org.fitness = fit_map[org.genome_id]
            else:
                comp_map = {}
                for org in population:
                    org.fitness, comp_map[org.genome_id] = evaluate_organism_on_tracks(
                        org, eval_tracks, gate_radius=GATE_RADIUS
                    )

            # --- Speciation ---
            for sp in species_list:
                sp.members.clear()
            for org in population:
                placed = False
                for sp in species_list:
                    if organism_distance(org, sp.representative) < compat_thresh:
                        sp.members.append(org)
                        org.species_id = sp.species_id
                        placed = True
                        break
                if not placed:
                    sp = Species(
                        species_id=next_species_id,
                        representative=org.clone(org.genome_id),
                        members=[org],
                        best_fitness=org.fitness,
                    )
                    org.species_id = next_species_id
                    next_species_id += 1
                    species_list.append(sp)

            species_list = [sp for sp in species_list if sp.members]
            for sp in species_list:
                sp.members.sort(key=lambda m: m.fitness, reverse=True)
                sp.representative = sp.members[0].clone(sp.members[0].genome_id)
                top_f = sp.members[0].fitness
                if top_f > sp.best_fitness + 1e-5:
                    sp.best_fitness = top_f
                    sp.stagnant_gens = 0
                else:
                    sp.stagnant_gens += 1

            if len(species_list) < cfg.target_species:
                compat_thresh = max(0.35, compat_thresh - 0.08)
            elif len(species_list) > cfg.target_species:
                compat_thresh = min(6.0, compat_thresh + 0.08)

            population.sort(key=lambda o: o.fitness, reverse=True)
            gen_champ = population[0]
            val_fit, val_comp = evaluate_organism_on_tracks(gen_champ, val_arena)
            if best_ever is None or val_fit > best_ever_val_fit:
                best_ever = gen_champ.clone(gen_champ.genome_id)
                best_ever_val_fit = val_fit
                best_ever_ecosystem = [
                    o.clone(o.genome_id)
                    for o in select_ecosystem(population, species_list, max_members=16)
                ]

            h_row = {
                "gen": gen,
                "best_fit": round(float(val_fit), 5),
                "val_comp": round(float(val_comp), 4),
                "train_fit": round(float(gen_champ.fitness), 5),
                "med_comp": round(float(np.median(list(comp_map.values()))), 4),
                "n_species": len(species_list),
                "champ_hidden": gen_champ.n_hidden,
                "champ_conns": gen_champ.n_enabled_conns,
                "mean_hidden": round(float(np.mean([o.n_hidden for o in population])), 2),
            }
            history.append(h_row)

            if gen in snap_gens:
                snapshots.append(
                    _record_generation_snapshot(
                        gen,
                        val_fit,
                        val_comp,
                        population,
                        species_list,
                        gauntlet,
                        grid_render=grid_render,
                    )
                )

            if verbose and (gen == 0 or (gen + 1) % 10 == 0 or gen == cfg.n_gens - 1):
                dt = time.perf_counter() - t0
                print(
                    f"[Gen {gen:3d}/{cfg.n_gens - 1}] "
                    f"val={val_fit:+.4f} dots_hit={val_comp * 100:5.1f}% "
                    f"(med={h_row['med_comp'] * 100:4.1f}%) "
                    f"sp={len(species_list):2d} "
                    f"hid={gen_champ.n_hidden}/{h_row['mean_hidden']:.1f} "
                    f"conns={gen_champ.n_enabled_conns:3d} ({dt:.1f}s)",
                    flush=True,
                )

            if gen == cfg.n_gens - 1:
                break

            tracker.start_generation()
            species_list.sort(key=lambda s: s.members[0].fitness, reverse=True)
            surviving_species = [
                sp
                for idx, sp in enumerate(species_list)
                if idx < 2 or sp.stagnant_gens < cfg.stagnation_limit
            ]
            if not surviving_species:
                surviving_species = species_list[:2]

            all_fits = [o.fitness for sp in surviving_species for o in sp.members]
            f_floor = min(all_fits) - 1e-4
            sp_scores = [
                sum(max(o.fitness - f_floor, 1e-6) / len(sp.members) for o in sp.members)
                for sp in surviving_species
            ]
            score_sum = max(sum(sp_scores), 1e-9)

            next_pop: list[OrganismGenome] = [gen_champ.clone(next_genome_id)]
            next_genome_id += 1

            for sp, sc in zip(surviving_species, sp_scores, strict=True):
                quota = max(1, int(round((sc / score_sum) * (cfg.pop_size - 1))))
                n_keep = max(1, int(math.ceil(len(sp.members) * cfg.survival_frac)))
                parents = sp.members[:n_keep]
                n_elite = min(cfg.elitism_per_species, len(parents), quota)
                for e_idx in range(n_elite):
                    if len(next_pop) < cfg.pop_size:
                        next_pop.append(parents[e_idx].clone(next_genome_id))
                        next_genome_id += 1
                for _ in range(quota - n_elite):
                    if len(next_pop) >= cfg.pop_size:
                        break
                    if len(parents) >= 2 and rng.random() < cfg.crossover_rate:
                        i1, i2 = rng.choice(len(parents), size=2, replace=False)
                        child = crossover_organism(
                            parents[int(i1)], parents[int(i2)], next_genome_id, rng
                        )
                    else:
                        p = parents[int(rng.integers(0, len(parents)))]
                        child = p.clone(next_genome_id)
                    next_genome_id += 1
                    child.mutate(tracker, rng)
                    next_pop.append(child)

            while len(next_pop) < cfg.pop_size:
                p = population[int(rng.integers(0, max(2, cfg.pop_size // 5)))]
                child = p.clone(next_genome_id)
                next_genome_id += 1
                child.mutate(tracker, rng)
                next_pop.append(child)

            population = next_pop
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    for org in population:
        org.fitness, _ = evaluate_organism_on_tracks(org, val_arena)
    population.sort(key=lambda o: o.fitness, reverse=True)
    final_ecosystem = select_ecosystem(population, species_list, max_members=16)
    if best_ever is not None and best_ever_ecosystem and best_ever_val_fit > population[0].fitness:
        final_ecosystem = best_ever_ecosystem

    # --- ZERO-SHOT 6-Test Gauntlet Evaluation ---
    gauntlet_report: list[dict[str, Any]] = []
    gauntlet_replay_meta: list[dict[str, Any]] = []

    for case in gauntlet:
        _, base_metrics = score_baselines_on_case(case)
        bases_render = evaluate_baselines(case.gauge, grid_render)
        eco_full = build_ecosystem_object(
            case.gauge, final_ecosystem, case.grid, record_champion_frames=True
        )
        if case.hidden_tau.size > 0:
            hid_mat = np.stack(
                [sp.eval(case.hidden_tau, clamp_nonneg=True) for sp in eco_full.species_spines],
                axis=0,
            )
            f_hid_eco = np.sum(eco_full.species_weights[:, None] * hid_mat, axis=0)
        else:
            f_hid_eco = np.zeros(0)

        min_raw_eco = float(
            np.sum(
                eco_full.species_weights
                * np.array([sp.y_min for sp in eco_full.species_spines], dtype=np.float64)
            )
        )
        m_hadron = score_curve_on_case(
            case, "Hadron Ecosystem", eco_full.f, f_hid_eco, min_raw=min_raw_eco
        )

        champ_sp = eco_full.champion_spine
        n_full_surv = sum(1 for sp in eco_full.species_spines if sp.survived_all)

        gauntlet_report.append(
            {
                "id": case.id,
                "title": case.title,
                "hadron_eco": m_hadron.__dict__,
                "baselines": {k: v.__dict__ for k, v in base_metrics.items()},
                "champ_survived": champ_sp.survived_all,
                "champ_reached": f"{champ_sp.dots_reached}/{champ_sp.n_targets}",
                "champ_hinges": [int(j) for j, h in enumerate(champ_sp.hinged) if h],
                "eco_survived": f"{n_full_surv}/{len(eco_full.species_spines)}",
            }
        )

        frames_json = [
            {
                "step_idx": fr.step_idx,
                "reached": fr.reached,
                "died": fr.died_reason,
                "span_xs": [[round(x, 4) for x in sx] for sx in fr.span_xs],
                "span_ys": [[round(y, 4) for y in sy] for sy in fr.span_ys],
                "hinged": fr.hinged,
                "ik_deltas": [round(d, 4) for d in fr.ik_deltas],
                "death_pt": (
                    [round(fr.death_pt[0], 4), round(fr.death_pt[1], 4)]
                    if fr.death_pt is not None
                    else None
                ),
            }
            for fr in champ_sp.frames
        ]

        gauntlet_replay_meta.append(
            {
                "id": case.id,
                "title": case.title,
                "subtitle": case.subtitle,
                "tau": [round(float(x), 5) for x in case.gauge.tau],
                "yn": [round(float(x), 5) for x in case.gauge.yn],
                "hidden_tau": [round(float(x), 5) for x in case.hidden_tau],
                "hidden_y": [round(float(x), 5) for x in case.hidden_y],
                "y_true": (
                    [round(float(x), 4) for x in np.interp(grid_render, case.grid, case.y_true)]
                    if case.y_true is not None
                    else None
                ),
                "baselines": {
                    k: [round(float(v), 4) for v in bc.f] for k, bc in bases_render.items()
                },
                "metrics": {
                    "hadron_eco": m_hadron.__dict__,
                    "cubic": base_metrics["cubic"].__dict__,
                    "pchip": base_metrics["pchip"].__dict__,
                    "helium": base_metrics["helium"].__dict__,
                },
                "champ_reached": f"{champ_sp.dots_reached}/{champ_sp.n_targets}",
                "eco_survived": f"{n_full_surv}/{len(eco_full.species_spines)}",
                "growth_frames": frames_json,
            }
        )

    checkpoint_payload = {
        "version": "hadron-vector-neat-v2",
        "config": cfg.__dict__,
        "steer_inputs": list(STEER_INPUT_NAMES),
        "steer_outputs": list(STEER_OUTPUT_NAMES),
        "ik_inputs": list(IK_INPUT_NAMES),
        "ik_outputs": list(IK_OUTPUT_NAMES),
        "ecosystem": [o.to_dict() for o in final_ecosystem],
        "gauntlet_report": gauntlet_report,
        "history": history,
    }

    replay_payload = {
        "version": "hadron-vector-replay-v2",
        "grid": [round(float(x), 5) for x in grid_render],
        "history": history,
        "cases": gauntlet_replay_meta,
        "snapshots": snapshots,
        "ecosystem": [o.to_dict() for o in final_ecosystem],
    }

    if checkpoint_out is not None:
        checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_out.write_text(json.dumps(checkpoint_payload, indent=2), encoding="utf-8")

    if replay_out is not None:
        replay_out.parent.mkdir(parents=True, exist_ok=True)
        replay_out.write_text(json.dumps(replay_payload), encoding="utf-8")

    return {
        "checkpoint": checkpoint_payload,
        "replay": replay_payload,
        "gauntlet_report": gauntlet_report,
        "elapsed_s": time.perf_counter() - t0,
    }


def load_ecosystem(checkpoint_path: Path) -> list[OrganismGenome]:
    raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    return [OrganismGenome.from_dict(o) for o in raw["ecosystem"]]


def format_gauntlet_table(report: list[dict[str, Any]]) -> str:
    """Format a head-to-head zero-shot Gauntlet benchmark table."""
    lines = [
        (
            f"{'Case':14s} | {'Alive':7s} | {'Metric':8s} | {'Hadron':>8s} | "
            f"{'Cubic':>8s} | {'PCHIP':>8s} | {'Helium':>8s}"
        ),
        "-" * 79,
    ]
    for row in report:
        h = row["hadron_eco"]
        b = row["baselines"]
        cid = str(row["id"])
        alive = str(row["champ_reached"])
        lines.append(
            f"{cid:14s} | {alive:>7s} | {'hidRMSE':8s} | {h['hidden_rmse']:8.4f} | "
            f"{b['cubic']['hidden_rmse']:8.4f} | {b['pchip']['hidden_rmse']:8.4f} | "
            f"{b['helium']['hidden_rmse']:8.4f}"
        )
        if h["true_rmse"] is not None:
            lines.append(
                f"{'':14s} | {'':7s} | {'trueRMSE':8s} | {h['true_rmse']:8.4f} | "
                f"{b['cubic']['true_rmse']:8.4f} | {b['pchip']['true_rmse']:8.4f} | "
                f"{b['helium']['true_rmse']:8.4f}"
            )
        lines.append(
            f"{'':14s} | {'':7s} | {'minY':8s} | {h['min_val']:+8.4f} | "
            f"{b['cubic']['min_val']:+8.4f} | {b['pchip']['min_val']:+8.4f} | "
            f"{b['helium']['min_val']:+8.4f}"
        )
        if b["cubic"]["zero_ring"] > 1e-4 or h["zero_ring"] > 1e-4:
            lines.append(
                f"{'':14s} | {'':7s} | {'zeroRing':8s} | {h['zero_ring']:8.4f} | "
                f"{b['cubic']['zero_ring']:8.4f} | {b['pchip']['zero_ring']:8.4f} | "
                f"{b['helium']['zero_ring']:8.4f}"
            )
    return "\n".join(lines)
