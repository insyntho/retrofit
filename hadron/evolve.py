"""Hadron NEAT Evolution Engine, Live Slime-Mold Ecosystem, & Replay Recorder.

Evolves a speciated population of causal FK/IK NEAT organisms from 0 hidden
neurons on the procedural geometric survival arena, records rich evolutionary
replay snapshots across the 6-test Gauntlet for the interactive Evolution Studio,
and deploys the surviving multi-species ecosystem with unsupervised slime-mold
pruning to form the continuous Analog Object + non-Gaussian Valley of Uncertainty.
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
    HEAD_INPUT_NAMES,
    HEAD_OUTPUT_NAMES,
    IK_INPUT_NAMES,
    IK_OUTPUT_NAMES,
    SpineResult,
    grow_from_gauge,
    grow_spine,
)


def evaluate_organism_on_tracks(
    org: OrganismGenome,
    tracks: list[ArenaTrack],
) -> tuple[float, dict[str, float]]:
    """Compute geometric survival fitness of one organism over a batch of arena tracks."""
    head_fn, ik_fn = org.compile()
    total_loss = 0.0
    by_regime: dict[str, list[float]] = {}

    for tr in tracks:
        sp = grow_spine(
            tr.tau,
            tr.yn,
            head_fn,
            ik_fn,
            origin_anchored=tr.origin_anchored,
            allow_socket=True,
            record_frames=False,
        )
        f_grid = sp.eval(tr.grid, clamp_nonneg=False)
        rmse_true = float(np.sqrt(np.mean((f_grid - tr.y_true) ** 2)))

        # Hidden checkpoint survival (unseen peaks & masked interior dots!)
        if tr.hidden_tau.size > 0:
            f_hid = sp.eval(tr.hidden_tau, clamp_nonneg=False)
            rmse_hid = float(np.sqrt(np.mean((f_hid - tr.hidden_y) ** 2)))
        else:
            rmse_hid = 0.0

        # Hard y >= 0 floor crash penalty
        crash_pen = 0.0
        if sp.y_min < -1e-4:
            crash_pen = 6.0 * math.sqrt(max(sp.crash_l2, 0.0)) + 2.8 * (-sp.y_min)

        # Flat zero-tail anti-ringing penalty
        zero_pen = 0.0
        if np.any(tr.zero_mask):
            zero_pen = 2.8 * float(np.sqrt(np.mean(f_grid[tr.zero_mask] ** 2)))

        # L0 anti-ringing (excess curvature sign flips)
        excess_infl = max(0, sp.total_inflections - tr.expected_inflections)
        ring_pen = 0.014 * excess_infl

        # Gentle clothoid fairness
        fair_pen = 0.0005 * math.log1p(sp.mvc_energy) + 0.0018 * math.log1p(sp.bend_energy)

        # Discrete C0 hinge discipline
        extra_hinges = max(0, sp.n_hinges - tr.expected_hinges)
        hinge_pen = 0.045 * extra_hinges

        # Pinned-joint honesty: lock tightly on clean data, allow socket damping on noisy data
        sock_rms = math.sqrt(max(sp.socket_l2, 0.0))
        pin_pen = (0.04 if tr.is_noisy else 1.6) * sock_rms

        w_true = 1.65 if tr.is_noisy else 1.0
        w_hid = 2.4 if tr.regime == "unseen_peak" else 1.3

        loss = (
            w_true * rmse_true
            + w_hid * rmse_hid
            + crash_pen
            + zero_pen
            + ring_pen
            + fair_pen
            + hinge_pen
            + pin_pen
        )
        total_loss += loss
        by_regime.setdefault(tr.regime, []).append(loss)

    mean_loss = total_loss / max(len(tracks), 1)
    # Gentle parsimony pressure so helpful hidden neurons thrive without bloat.
    mean_loss += 0.00004 * org.n_hidden + 0.000005 * org.n_enabled_conns
    regime_means = {k: float(np.mean(v)) for k, v in by_regime.items()}
    return -mean_loss, regime_means


def _eval_worker_chunk(
    args: tuple[list[OrganismGenome], list[ArenaTrack]],
) -> list[tuple[int, float]]:
    orgs, tracks = args
    out: list[tuple[int, float]] = []
    for org in orgs:
        fit, _ = evaluate_organism_on_tracks(org, tracks)
        out.append((org.genome_id, fit))
    return out


def unsupervised_slime_energy(sp: SpineResult) -> float:
    """Purely geometric self-energy used for live slime-mold pruning at inference time.

    Uses ZERO ground truth: penalizes y < 0 floor crashes, excessive curvature
    sign flips (ringing), extreme bending/MVC stress, excessive hinges, and
    unnecessary socket drift.
    """
    crash = 0.0
    if sp.y_min < -1e-4:
        crash = 16.0 * math.sqrt(max(sp.crash_l2, 0.0)) + 7.5 * (-sp.y_min)
    return (
        crash
        + 0.032 * sp.total_inflections
        + 0.012 * math.log1p(sp.mvc_energy)
        + 0.018 * math.log1p(sp.bend_energy)
        + 0.065 * sp.n_hinges
        + 0.45 * math.sqrt(max(sp.socket_l2, 0.0))
    )


@dataclass
class EcosystemObject:
    """Hadron Analog Object + non-Gaussian Valley of Uncertainty built by surviving species."""

    grid: np.ndarray
    f: np.ndarray  # [G] weighted consensus Analog Object (>= 0)
    lower: np.ndarray  # [G] weighted 5th-percentile Valley lower bound (>= 0)
    upper: np.ndarray  # [G] weighted 95th-percentile Valley upper bound
    sigma: np.ndarray  # [G] weighted spread across surviving species
    species_spines: list[SpineResult]
    species_weights: np.ndarray
    species_energies: np.ndarray
    champion_spine: SpineResult  # best surviving spine (with optional GrowthFrames!)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Exact weighted quantile along axis 0 of ``values [K, G]`` with weights ``[K]``."""
    k_cnt, g_cnt = values.shape
    out = np.empty(g_cnt, dtype=np.float64)
    for g in range(g_cnt):
        col = values[:, g]
        order = np.argsort(col)
        sc = col[order]
        sw = weights[order]
        cdf = np.cumsum(sw)
        cdf = (cdf - 0.5 * sw) / max(float(cdf[-1]), 1e-12)
        out[g] = float(np.interp(q, cdf, sc))
    return out


def build_ecosystem_object(
    gauge: GaugeSlice,
    ecosystem: list[OrganismGenome],
    grid: np.ndarray,
    *,
    beta: float = 8.0,
    record_champion_frames: bool = False,
) -> EcosystemObject:
    """Grow all surviving NEAT species causally on ``gauge``, prune bad shoots, & fuse."""
    spines: list[SpineResult] = []
    energies: list[float] = []
    curves_raw: list[np.ndarray] = []

    for idx, org in enumerate(ecosystem):
        head_fn, ik_fn = org.compile()
        sp = grow_from_gauge(
            gauge,
            head_fn,
            ik_fn,
            allow_socket=True,
            record_frames=(record_champion_frames and idx == 0),
        )
        spines.append(sp)
        energies.append(unsupervised_slime_energy(sp))
        curves_raw.append(sp.eval(grid, clamp_nonneg=True))

    e_arr = np.asarray(energies, dtype=np.float64)
    e_min = float(np.min(e_arr))
    logits = -beta * (e_arr - e_min)
    logits = np.clip(logits, -40.0, 0.0)
    w = np.exp(logits)
    w_sum = float(np.sum(w))
    w = w / w_sum if w_sum > 1e-12 else np.full(len(ecosystem), 1.0 / len(ecosystem))

    # Re-record growth frames on the actual winning survivor if index 0 wasn't best!
    best_idx = int(np.argmax(w))
    champ = spines[best_idx]
    if record_champion_frames and not champ.frames:
        h_fn, i_fn = ecosystem[best_idx].compile()
        champ = grow_from_gauge(gauge, h_fn, i_fn, allow_socket=True, record_frames=True)
        spines[best_idx] = champ

    mat = np.stack(curves_raw, axis=0)  # [K, G]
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
    """Select a diverse surviving ecosystem (champion of each species + top global elites)."""
    chosen: list[OrganismGenome] = []
    seen: set[int] = set()

    # 1. Take the fittest champion from every surviving species first (diversity!).
    active_species = [sp for sp in species_list if sp.members]
    active_species.sort(key=lambda s: max(m.fitness for m in s.members), reverse=True)
    for sp in active_species:
        best_m = max(sp.members, key=lambda m: m.fitness)
        if best_m.genome_id not in seen:
            chosen.append(best_m)
            seen.add(best_m.genome_id)
        if len(chosen) >= max_members:
            return chosen

    # 2. Fill remaining slots with distinct high-fitness organisms.
    ranked = sorted(population, key=lambda m: m.fitness, reverse=True)
    for org in ranked:
        if org.genome_id not in seen:
            chosen.append(org)
            seen.add(org.genome_id)
        if len(chosen) >= max_members:
            break
    return chosen


def _record_generation_snapshot(
    gen: int,
    population: list[OrganismGenome],
    species_list: list[Species],
    gauntlet: list[GauntletCase],
    *,
    max_swarm_render: int = 36,
    grid_render: np.ndarray,
) -> dict[str, Any]:
    """Record compact visual snapshot of the current generation across all 6 Gauntlet curves."""
    ranked = sorted(population, key=lambda o: o.fitness, reverse=True)
    champ = ranked[0]
    ecosystem = select_ecosystem(population, species_list, max_members=14)

    # Sample up to max_swarm_render organisms across the full fitness/species range so
    # you can literally see both winners AND struggling/crashing mutants!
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
            h_fn, i_fn = org.compile()
            sp = grow_from_gauge(case.gauge, h_fn, i_fn, allow_socket=True, record_frames=False)
            ys = sp.eval(grid_render, clamp_nonneg=False)
            swarm_paths.append(
                {
                    "id": org.genome_id,
                    "sp": org.species_id,
                    "fit": round(org.fitness, 4),
                    "y": [round(float(v), 4) for v in ys],
                    "crashed": bool(sp.y_min < -0.003),
                    "crash_pts": [[round(cx, 4), round(cy, 4)] for cx, cy in sp.crash_points[:3]],
                    "hinges": [int(j) for j, h in enumerate(sp.hinged) if h],
                    "y_min": round(float(sp.y_min), 4),
                }
            )

        eco_obj = build_ecosystem_object(
            case.gauge, ecosystem, grid_render, record_champion_frames=False
        )
        curves_snap[case.id] = {
            "swarm": swarm_paths,
            "consensus": [round(float(v), 4) for v in eco_obj.f],
            "lower": [round(float(v), 4) for v in eco_obj.lower],
            "upper": [round(float(v), 4) for v in eco_obj.upper],
            "champ_y": swarm_paths[0]["y"],
            "champ_hinges": swarm_paths[0]["hinges"],
        }

    return {
        "gen": gen,
        "best_fit": round(float(champ.fitness), 5),
        "med_fit": round(float(np.median([o.fitness for o in ranked])), 5),
        "n_species": len([s for s in species_list if s.members]),
        "champ_hidden": champ.n_hidden,
        "champ_conns": champ.n_enabled_conns,
        "mean_hidden": round(float(np.mean([o.n_hidden for o in population])), 2),
        "champion_brain": champ.to_dict(),
        "curves": curves_snap,
    }


def _snapshot_schedule(n_gens: int) -> set[int]:
    """Dense snapshots early where dramatic evolution happens, steady cadence afterward."""
    pts = {0, 1, 2, 3, 5, 8, 12, 16, 22, 30, 40, 55, 70, 90, 115, 140, n_gens - 1}
    step = max(15, n_gens // 14)
    for g in range(0, n_gens, step):
        pts.add(g)
    return {g for g in pts if 0 <= g < n_gens}


@dataclass
class EvolutionConfig:
    """Hyperparameters for Hadron True NEAT evolution."""

    pop_size: int = 160
    n_gens: int = 140
    tracks_per_gen: int = 32
    val_tracks: int = 32
    target_species: int = 10
    compat_thresh: float = 1.6
    elitism_per_species: int = 2
    survival_frac: float = 0.35
    crossover_rate: float = 0.72
    stagnation_limit: int = 25
    seed: int = 42
    n_workers: int = 4


def run_evolution(
    cfg: EvolutionConfig,
    *,
    checkpoint_out: Path | None = None,
    replay_out: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full True NEAT evolution from 0 hidden neurons, benchmark, and export replay."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    tracker = InnovationTracker(start_innov=1)
    next_genome_id = 1
    next_species_id = 1

    # Create Gen 0 population: 0 hidden neurons!
    population: list[OrganismGenome] = []
    for _ in range(cfg.pop_size):
        population.append(OrganismGenome.create_minimal(next_genome_id, tracker, rng))
        next_genome_id += 1

    species_list: list[Species] = []
    compat_thresh = cfg.compat_thresh

    gauntlet = build_gauntlet()
    grid_render = np.linspace(0.0, 1.0, 96, dtype=np.float64)
    snap_gens = _snapshot_schedule(cfg.n_gens)

    # Separate held-out validation arena (never trained on directly!)
    val_rng = np.random.default_rng(cfg.seed + 9999)
    val_arena = sample_arena_batch(val_rng, n_tracks=cfg.val_tracks)

    # Stable core training arena (75% fixed + 25% rotated every 4 gens for smooth evolution!)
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

            # --- Parallel Fitness Evaluation ---
            if pool is not None:
                chunk_sz = max(1, (len(population) + cfg.n_workers - 1) // cfg.n_workers)
                chunks = [
                    (population[i : i + chunk_sz], eval_tracks)
                    for i in range(0, len(population), chunk_sz)
                ]
                fit_map: dict[int, float] = {}
                for chunk_res in pool.map(_eval_worker_chunk, chunks):
                    for gid, fit in chunk_res:
                        fit_map[gid] = fit
                for org in population:
                    org.fitness = fit_map[org.genome_id]
            else:
                for org in population:
                    org.fitness, _ = evaluate_organism_on_tracks(org, eval_tracks)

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

            # Adapt compatibility threshold gently toward target_species
            if len(species_list) < cfg.target_species:
                compat_thresh = max(0.35, compat_thresh - 0.08)
            elif len(species_list) > cfg.target_species:
                compat_thresh = min(6.0, compat_thresh + 0.08)

            population.sort(key=lambda o: o.fitness, reverse=True)
            gen_champ = population[0]
            val_fit, _ = evaluate_organism_on_tracks(gen_champ, val_arena)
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
                "train_fit": round(float(gen_champ.fitness), 5),
                "med_fit": round(float(np.median([o.fitness for o in population])), 5),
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
                    f"val={val_fit:+.4f} train={gen_champ.fitness:+.4f} "
                    f"species={len(species_list):2d} "
                    f"hidden(champ/avg)={gen_champ.n_hidden}/{h_row['mean_hidden']:.1f} "
                    f"conns={gen_champ.n_enabled_conns:3d} ({dt:.1f}s)",
                    flush=True,
                )

            if gen == cfg.n_gens - 1:
                break

            # --- Reproduction with Explicit Fitness Sharing & Stagnation Pruning ---
            tracker.start_generation()
            # Protect top 2 species from stagnation cull
            species_list.sort(key=lambda s: s.members[0].fitness, reverse=True)
            surviving_species = [
                sp
                for idx, sp in enumerate(species_list)
                if idx < 2 or sp.stagnant_gens < cfg.stagnation_limit
            ]
            if not surviving_species:
                surviving_species = species_list[:2]

            # Shift fitnesses positive for proportional offspring allocation
            all_fits = [o.fitness for sp in surviving_species for o in sp.members]
            f_floor = min(all_fits) - 1e-4
            sp_scores = []
            for sp in surviving_species:
                adj = [max(o.fitness - f_floor, 1e-6) / len(sp.members) for o in sp.members]
                sp_scores.append(sum(adj))
            score_sum = max(sum(sp_scores), 1e-9)

            next_pop: list[OrganismGenome] = []
            # Global champion guaranteed survival
            next_pop.append(gen_champ.clone(next_genome_id))
            next_genome_id += 1

            for sp, sc in zip(surviving_species, sp_scores, strict=True):
                quota = max(1, int(round((sc / score_sum) * (cfg.pop_size - 1))))
                n_keep = max(1, int(math.ceil(len(sp.members) * cfg.survival_frac)))
                parents = sp.members[:n_keep]

                # Per-species elitism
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

    # Final ecosystem from the final population (re-ranked on held-out val_arena!)
    for org in population:
        org.fitness, _ = evaluate_organism_on_tracks(org, val_arena)
    population.sort(key=lambda o: o.fitness, reverse=True)
    final_ecosystem = select_ecosystem(population, species_list, max_members=16)
    if best_ever is not None and best_ever_ecosystem and best_ever_val_fit > population[0].fitness:
        final_ecosystem = best_ever_ecosystem

    # --- Honest Gauntlet Evaluation vs Cubic, PCHIP, Helium ---
    gauntlet_report: list[dict[str, Any]] = []
    gauntlet_replay_meta: list[dict[str, Any]] = []

    for case in gauntlet:
        bases_full, base_metrics = score_baselines_on_case(case)
        bases_render = evaluate_baselines(case.gauge, grid_render)
        eco_full = build_ecosystem_object(
            case.gauge, final_ecosystem, case.grid, record_champion_frames=True
        )
        # Evaluate hidden checkpoints with the exact same surviving ecosystem weights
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

        # Also score champion organism standalone
        champ_sp = eco_full.champion_spine
        f_ch_grid = champ_sp.eval(case.grid, clamp_nonneg=False)
        f_ch_hid = (
            champ_sp.eval(case.hidden_tau, clamp_nonneg=False)
            if case.hidden_tau.size > 0
            else np.zeros(0)
        )
        m_champ = score_curve_on_case(
            case, "Hadron Champion", f_ch_grid, f_ch_hid, min_raw=champ_sp.y_min
        )

        gauntlet_report.append(
            {
                "id": case.id,
                "title": case.title,
                "hadron_eco": m_hadron.__dict__,
                "hadron_champ": m_champ.__dict__,
                "baselines": {k: v.__dict__ for k, v in base_metrics.items()},
                "champ_hinges": [int(j) for j, h in enumerate(champ_sp.hinged) if h],
                "n_survivors": int(np.sum(eco_full.species_weights >= 0.01)),
            }
        )

        # Serialize case + baselines + step-by-step causal FK/IK GrowthFrames for Evolution Studio!
        frames_json = [
            {
                "head_idx": fr.head_idx,
                "taus": [round(x, 5) for x in fr.taus],
                "ys": [round(x, 5) for x in fr.ys],
                "theta_in": [round(x, 5) for x in fr.theta_in],
                "theta_out": [round(x, 5) for x in fr.theta_out],
                "alpha_out": [round(x, 4) for x in fr.alpha_out],
                "alpha_in": [round(x, 4) for x in fr.alpha_in],
                "hinged": fr.hinged,
                "ik_deltas": [round(x, 5) for x in fr.ik_deltas],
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
                "origin_anchored": case.gauge.origin_anchored,
                "hidden_tau": [round(float(x), 5) for x in case.hidden_tau],
                "hidden_y": [round(float(x), 5) for x in case.hidden_y],
                "y_true": (
                    [round(float(x), 4) for x in np.interp(grid_render, case.grid, case.y_true)]
                    if case.y_true is not None
                    else None
                ),
                "kink_tau": round(case.kink_tau, 4) if case.kink_tau is not None else None,
                "baselines": {
                    k: [round(float(v), 4) for v in bc.f] for k, bc in bases_render.items()
                },
                "metrics": {
                    "hadron_eco": m_hadron.__dict__,
                    "cubic": base_metrics["cubic"].__dict__,
                    "pchip": base_metrics["pchip"].__dict__,
                    "helium": base_metrics["helium"].__dict__,
                },
                "growth_frames": frames_json,
            }
        )

    checkpoint_payload = {
        "version": "hadron-neat-v1",
        "config": cfg.__dict__,
        "head_inputs": list(HEAD_INPUT_NAMES),
        "head_outputs": list(HEAD_OUTPUT_NAMES),
        "ik_inputs": list(IK_INPUT_NAMES),
        "ik_outputs": list(IK_OUTPUT_NAMES),
        "ecosystem": [o.to_dict() for o in final_ecosystem],
        "gauntlet_report": gauntlet_report,
        "history": history,
    }

    replay_payload = {
        "version": "hadron-replay-v1",
        "grid": [round(float(x), 5) for x in grid_render],
        "head_inputs": list(HEAD_INPUT_NAMES),
        "head_outputs": list(HEAD_OUTPUT_NAMES),
        "ik_inputs": list(IK_INPUT_NAMES),
        "ik_outputs": list(IK_OUTPUT_NAMES),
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
    """Load an evolved Hadron NEAT ecosystem checkpoint from JSON."""
    raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    return [OrganismGenome.from_dict(o) for o in raw["ecosystem"]]


def format_gauntlet_table(report: list[dict[str, Any]]) -> str:
    """Format a clean head-to-head benchmark table comparing Hadron vs classical baselines."""
    lines = [
        (
            f"{'Case':16s} | {'Metric':8s} | {'Hadron':>9s} | "
            f"{'Cubic':>9s} | {'PCHIP':>9s} | {'Helium':>9s}"
        ),
        "-" * 74,
    ]
    for row in report:
        h = row["hadron_eco"]
        b = row["baselines"]
        cid = str(row["id"])
        lines.append(
            f"{cid:16s} | {'hidRMSE':8s} | {h['hidden_rmse']:9.4f} | "
            f"{b['cubic']['hidden_rmse']:9.4f} | {b['pchip']['hidden_rmse']:9.4f} | "
            f"{b['helium']['hidden_rmse']:9.4f}"
        )
        if h["true_rmse"] is not None:
            lines.append(
                f"{'':16s} | {'trueRMSE':8s} | {h['true_rmse']:9.4f} | "
                f"{b['cubic']['true_rmse']:9.4f} | {b['pchip']['true_rmse']:9.4f} | "
                f"{b['helium']['true_rmse']:9.4f}"
            )
        lines.append(
            f"{'':16s} | {'minY':8s} | {h['min_val']:+9.4f} | "
            f"{b['cubic']['min_val']:+9.4f} | {b['pchip']['min_val']:+9.4f} | "
            f"{b['helium']['min_val']:+9.4f}"
        )
        if b["cubic"]["zero_ring"] > 1e-4 or h["zero_ring"] > 1e-4:
            lines.append(
                f"{'':16s} | {'zeroRing':8s} | {h['zero_ring']:9.4f} | "
                f"{b['cubic']['zero_ring']:9.4f} | {b['pchip']['zero_ring']:9.4f} | "
                f"{b['helium']['zero_ring']:9.4f}"
            )
    return "\n".join(lines)
