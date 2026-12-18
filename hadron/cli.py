"""CLI to evolve a single Hadron NEAT organism, benchmark zero-shot, and render live studio."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from hadron.evolve import EvolutionConfig, format_gauntlet_table, run_evolution
from hadron.visualize import render_evolution_studio


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pop", type=int, default=160, help="Internal NEAT training pool size.")
    parser.add_argument("--gens", type=int, default=160, help="Number of NEAT generations.")
    parser.add_argument("--tracks", type=int, default=24, help="Arena tracks per generation.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/hadron_cpu"),
        help="Output directory for single-champion checkpoint, replay JSON, and Studio HTML.",
    )
    args = parser.parse_args(argv)

    cfg = EvolutionConfig(
        pop_size=args.pop,
        n_gens=args.gens,
        tracks_per_gen=args.tracks,
        val_tracks=max(32, args.tracks),
        seed=args.seed,
        n_workers=args.workers,
    )
    ckpt_path = args.out_dir / "hadron_champion.json"
    replay_path = args.out_dir / "evolution_replay.json"
    studio_path = args.out_dir / "evolution_studio.html"

    res = run_evolution(cfg, checkpoint_out=ckpt_path, replay_out=replay_path, verbose=True)
    render_evolution_studio(replay_path, studio_path)

    print("\n=== 6-TEST ZERO-SHOT GAUNTLET: ONE SINGLE HADRON GUY vs BASELINES ===")
    print(format_gauntlet_table(res["gauntlet_report"]))
    print(f"\nSaved single champion -> {ckpt_path}")
    print(f"Saved replay lineage  -> {replay_path}")
    print(f"Saved live studio     -> {studio_path}")
    print(f"Elapsed               -> {res['elapsed_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
