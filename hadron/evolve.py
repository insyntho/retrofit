"""Hadron Single-Organism Pure Dot-by-Dot Survival NEAT Evolution & Replay Recorder.

ZERO ground-truth curve fitting. ZERO swarm/ensemble voting at test time.

One single NEAT organism starts at 0 hidden neurons and evolves strictly by
driving dot-to-dot across open space using 2D vector steering + pinned-joint
backward tail-bending IK:
- Reach every dot P_{k+1} alive inside its gate without slamming into y < 0
- Smooth low-jerk, low-fishtail steering so roundness emerges purely from inertia
- Bend the already-grown tail elastically behind reached joints, or pop a C0
  hinge on genuine zero cliffs / regime switches

Worst-case (CVaR) + full-track completion pressure ensures ONE single brain
must learn to survive ALL 8 regimes by itself — no 16-species voting crutch.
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
from hadron.gauntlet import (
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

    finish_bonus = 0.45 if sp.survived_all else 0.0
    hinge_cost = min(0.85, 0.12 * sp.n_hinges)
    crash_cost = 0.30 * math.sqrt(max(sp.crash_l2, 0.0)) if sp.y_min < -1e-4 else 0.0

    return progress + mean_qual + finish_bonus - hinge_cost - crash_cost


def evaluate_organism_on_tracks(
    org: OrganismGenome,
    tracks: list[ArenaTrack],
    *,
    gate_radius: float = GATE_RADIUS,
) -> tuple[float, float, float]:
    """Evaluate ONE single organism strictly on dot-by-dot survival (ZERO y_true!).

    Uses mean + bottom-25% CVaR + worst-track score + full-track survival rate so
    a single brain CANNOT cheat by ignoring cliffs/switches.

    Returns ``(fitness, mean_dots_hit_frac, tracks_all_alive_frac)``.
    """
    steer_fn, ik_fn = org.compile()
    scores: list[float] = []
    comp_sum = 0.0
    alive_cnt = 0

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
        scores.append(survival_score_spine(sp))
        comp_sum += sp.dots_reached / max(sp.n_targets, 1)
        if sp.survived_all:
            alive_cnt += 1

    n_tr = max(len(tracks), 1)
    mean_score = sum(scores) / n_tr
    scores_sorted = sorted(scores)
    k_bot = max(1, n_tr // 4)
    cvar_score = sum(scores_sorted[:k_bot]) / k_bot
    worst_score = scores_sorted[0]
    mean_comp = comp_sum / n_tr
    all_alive_frac = alive_cnt / n_tr

    fitness = (
        0.50 * mean_score
        + 0.25 * cvar_score
        + 0.15 * worst_score
        + 0.55 * all_alive_frac
    )
    # Tiny parsimony pressure so sprouted hidden neurons earn their keep.
    fitness -= 0.00015 * org.n_hidden + 0.00001 * org.n_enabled_conns
    return fitness, mean_comp, all_alive_frac


def _eval_worker_chunk(
    args: tuple[list[OrganismGenome], list[ArenaTrack], float],
) -> list[tuple[int, float, float, float]]:
    orgs, tracks, gate_radius = args
    out: list[tuple[int, float, float, float]] = []
    for org in orgs:
        fit, comp, alive = evaluate_organism_on_tracks(org, tracks, gate_radius=gate_radius)
        out.append((org.genome_id, fit, comp, alive))
    return out


def _lineage_schedule(n_gens: int) -> set[int]:
    pts = {0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 95, 120, 145, n_gens - 1}
    step = max(15, n_gens // 14)
    for g in range(0, n_gens, step):
        pts.add(g)
    return {g for g in pts if 0 <= g < n_gens}


@dataclass
class EvolutionConfig:
    """Hyperparameters for Hadron Single-Organism Dot-by-Dot Survival NEAT."""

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
    """Evolve ONE single NEAT organism from 0 hidden neurons via dot-by-dot survival."""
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
    snap_gens = _lineage_schedule(cfg.n_gens)

    val_rng = np.random.default_rng(cfg.seed + 9999)
    val_arena = sample_arena_batch(val_rng, n_tracks=cfg.val_tracks)

    core_rng = np.random.default_rng(cfg.seed + 500)
    n_core = max(8, (cfg.tracks_per_gen * 3) // 4)
    n_rot = max(8, cfg.tracks_per_gen - n_core)
    core_tracks = sample_arena_batch(core_rng, n_tracks=n_core)
    rot_tracks = sample_arena_batch(np.random.default_rng(cfg.seed + 1000), n_tracks=n_rot)

    history: list[dict[str, Any]] = []
    lineage: list[dict[str, Any]] = []
    best_ever: OrganismGenome | None = None
    best_ever_val_fit: float = -1e9
    best_ever_val_comp: float = 0.0
    best_ever_val_alive: float = 0.0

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
                    for gid, fit, comp, _alive in chunk_res:
                        fit_map[gid] = fit
                        comp_map[gid] = comp
                for org in population:
                    org.fitness = fit_map[org.genome_id]
            else:
                comp_map = {}
                for org in population:
                    org.fitness, comp_map[org.genome_id], _ = evaluate_organism_on_tracks(
                        org, eval_tracks, gate_radius=GATE_RADIUS
                    )

            # --- Internal NEAT Speciation (protects structural mutations during training) ---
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
            val_fit, val_comp, val_alive = evaluate_organism_on_tracks(gen_champ, val_arena)

            improved = best_ever is None or val_fit > best_ever_val_fit
            if improved:
                best_ever = gen_champ.clone(gen_champ.genome_id)
                best_ever_val_fit = val_fit
                best_ever_val_comp = val_comp
                best_ever_val_alive = val_alive

            h_row = {
                "gen": gen,
                "best_fit": round(float(val_fit), 5),
                "val_comp": round(float(val_comp), 4),
                "val_alive": round(float(val_alive), 4),
                "train_fit": round(float(gen_champ.fitness), 5),
                "med_comp": round(float(np.median(list(comp_map.values()))), 4),
                "champ_hidden": gen_champ.n_hidden,
                "champ_conns": gen_champ.n_enabled_conns,
            }
            history.append(h_row)

            # Record real single-champion breakthroughs (Gen 0 -> monotonic best_ever -> final)
            last_rec_fit = lineage[-1]["val_fit"] if lineage else -1e9
            should_rec = (
                gen == 0
                or gen == cfg.n_gens - 1
                or (improved and (val_fit - last_rec_fit >= 0.05 or len(lineage) < 5))
                or (gen in snap_gens and improved)
            )
            if should_rec and best_ever is not None:
                lineage.append(
                    {
                        "gen": gen,
                        "val_fit": round(float(best_ever_val_fit), 5),
                        "val_comp": round(float(best_ever_val_comp), 4),
                        "val_alive": round(float(best_ever_val_alive), 4),
                        "hidden": best_ever.n_hidden,
                        "conns": best_ever.n_enabled_conns,
                        "brain": best_ever.to_dict(),
                    }
                )

            if verbose and (gen == 0 or (gen + 1) % 10 == 0 or gen == cfg.n_gens - 1):
                dt = time.perf_counter() - t0
                print(
                    f"[Gen {gen:3d}/{cfg.n_gens - 1}] "
                    f"val={val_fit:+.4f} dots={val_comp * 100:5.1f}% "
                    f"full_alive={val_alive * 100:5.1f}% "
                    f"hid={gen_champ.n_hidden:2d} "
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
            if best_ever is not None:
                next_pop.append(best_ever.clone(next_genome_id))
                next_genome_id += 1

            for sp, sc in zip(surviving_species, sp_scores, strict=True):
                quota = max(1, int(round((sc / score_sum) * (cfg.pop_size - 2))))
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

    # Pick the single best champion across the final population and best_ever
    for org in population:
        org.fitness, _, _ = evaluate_organism_on_tracks(org, val_arena)
    population.sort(key=lambda o: o.fitness, reverse=True)
    champion = population[0]
    if best_ever is not None and best_ever_val_fit > champion.fitness:
        champion = best_ever

    # Make sure the final lineage entry matches the exact final champion
    c_val_fit, c_val_comp, c_val_alive = evaluate_organism_on_tracks(champion, val_arena)
    if lineage:
        lineage[-1] = {
            "gen": cfg.n_gens - 1,
            "val_fit": round(float(c_val_fit), 5),
            "val_comp": round(float(c_val_comp), 4),
            "val_alive": round(float(c_val_alive), 4),
            "hidden": champion.n_hidden,
            "conns": champion.n_enabled_conns,
            "brain": champion.to_dict(),
        }

    # --- ZERO-SHOT 6-Test Gauntlet Evaluation (STRICTLY ONE SINGLE ORGANISM!) ---
    gauntlet_report: list[dict[str, Any]] = []
    gauntlet_replay_meta: list[dict[str, Any]] = []
    s_fn, i_fn = champion.compile()

    for case in gauntlet:
        _, base_metrics = score_baselines_on_case(case)
        bases_render = evaluate_baselines(case.gauge, grid_render)
        sp = grow_from_gauge(case.gauge, s_fn, i_fn, record_frames=True)

        f_grid = sp.eval(case.grid, clamp_nonneg=True)
        f_hid = (
            sp.eval(case.hidden_tau, clamp_nonneg=True)
            if case.hidden_tau.size > 0
            else np.zeros(0)
        )
        m_hadron = score_curve_on_case(case, "Hadron (Single)", f_grid, f_hid, min_raw=sp.y_min)

        gauntlet_report.append(
            {
                "id": case.id,
                "title": case.title,
                "hadron": m_hadron.__dict__,
                "baselines": {k: v.__dict__ for k, v in base_metrics.items()},
                "survived": sp.survived_all,
                "reached": f"{sp.dots_reached}/{sp.n_targets}",
                "died_reason": sp.died_reason,
                "hinges": [int(j) for j, h in enumerate(sp.hinged) if h],
            }
        )

        gauntlet_replay_meta.append(
            {
                "id": case.id,
                "title": case.title,
                "subtitle": case.subtitle,
                "tau": [round(float(x), 5) for x in case.gauge.tau],
                "yn": [round(float(x), 5) for x in case.gauge.yn],
                "y_true": (
                    [round(float(x), 4) for x in np.interp(grid_render, case.grid, case.y_true)]
                    if case.y_true is not None
                    else None
                ),
                "baselines": {
                    k: [round(float(v), 4) for v in bc.f] for k, bc in bases_render.items()
                },
                "metrics": {
                    "hadron": m_hadron.__dict__,
                    "cubic": base_metrics["cubic"].__dict__,
                    "pchip": base_metrics["pchip"].__dict__,
                    "helium": base_metrics["helium"].__dict__,
                },
                "reached": f"{sp.dots_reached}/{sp.n_targets}",
                "survived": sp.survived_all,
                "hinges": [int(j) for j, h in enumerate(sp.hinged) if h],
            }
        )

    checkpoint_payload = {
        "version": "hadron-single-vector-neat-v3",
        "config": cfg.__dict__,
        "steer_inputs": list(STEER_INPUT_NAMES),
        "steer_outputs": list(STEER_OUTPUT_NAMES),
        "ik_inputs": list(IK_INPUT_NAMES),
        "ik_outputs": list(IK_OUTPUT_NAMES),
        "champion": champion.to_dict(),
        "gauntlet_report": gauntlet_report,
        "history": history,
    }

    replay_payload = {
        "version": "hadron-single-replay-v3",
        "grid": [round(float(x), 5) for x in grid_render],
        "history": history,
        "cases": gauntlet_replay_meta,
        "lineage": lineage,
        "champion": champion.to_dict(),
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


def load_champion(checkpoint_path: Path) -> OrganismGenome:
    """Load the single evolved Hadron NEAT champion organism."""
    raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    return OrganismGenome.from_dict(raw["champion"])


def format_gauntlet_table(report: list[dict[str, Any]]) -> str:
    """Format a head-to-head zero-shot Gauntlet benchmark table (single organism vs baselines)."""
    lines = [
        (
            f"{'Case':14s} | {'Alive':7s} | {'Hinges':8s} | {'Metric':8s} | {'Hadron':>8s} | "
            f"{'Cubic':>8s} | {'PCHIP':>8s} | {'Helium':>8s}"
        ),
        "-" * 90,
    ]
    for row in report:
        h = row["hadron"]
        b = row["baselines"]
        cid = str(row["id"])
        alive = str(row["reached"])
        h_str = ",".join(str(x) for x in row["hinges"]) if row["hinges"] else "-"
        lines.append(
            f"{cid:14s} | {alive:>7s} | {h_str:>8s} | {'hidRMSE':8s} | {h['hidden_rmse']:8.4f} | "
            f"{b['cubic']['hidden_rmse']:8.4f} | {b['pchip']['hidden_rmse']:8.4f} | "
            f"{b['helium']['hidden_rmse']:8.4f}"
        )
        if h["true_rmse"] is not None:
            lines.append(
                f"{'':14s} | {'':7s} | {'':8s} | {'trueRMSE':8s} | {h['true_rmse']:8.4f} | "
                f"{b['cubic']['true_rmse']:8.4f} | {b['pchip']['true_rmse']:8.4f} | "
                f"{b['helium']['true_rmse']:8.4f}"
            )
        lines.append(
            f"{'':14s} | {'':7s} | {'':8s} | {'minY':8s} | {h['min_val']:+8.4f} | "
            f"{b['cubic']['min_val']:+8.4f} | {b['pchip']['min_val']:+8.4f} | "
            f"{b['helium']['min_val']:+8.4f}"
        )
        if b["cubic"]["zero_ring"] > 1e-4 or h["zero_ring"] > 1e-4:
            lines.append(
                f"{'':14s} | {'':7s} | {'':8s} | {'zeroRing':8s} | {h['zero_ring']:8.4f} | "
                f"{b['cubic']['zero_ring']:8.4f} | {b['pchip']['zero_ring']:8.4f} | "
                f"{b['helium']['zero_ring']:8.4f}"
            )
    return "\n".join(lines)
