"""CLI to run Hadron Two-Story Symbolic ODE Morphogenesis, benchmark, and render live Studio."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hadron.baselines import evaluate_baselines
from hadron.gauge import make_gauge
from hadron.gauntlet import build_gauntlet, score_baselines_on_case, score_trajectory_on_case
from hadron.morph import MorphConfig, MorphResult, evolve_from_gauge
from hadron.visualize import render_evolution_studio


def _serialize_morph_case(
    case_id: str,
    title: str,
    subtitle: str,
    res: MorphResult,
    grid_render: np.ndarray,
    *,
    y_true_grid: np.ndarray | None = None,
    baselines_render: dict[str, list[float]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "title": title,
        "subtitle": subtitle,
        "tau": [round(float(x), 5) for x in res.taus],
        "yn": [round(float(x), 5) for x in res.yn],
        "y_true": (
            [round(float(x), 4) for x in y_true_grid] if y_true_grid is not None else None
        ),
        "baselines": baselines_render or {},
        "metrics": metrics or {},
        "story1_gens": res.story1_gens,
        "story2_gens": res.story2_gens,
        "winner": res.winner.to_dict(),
        "pareto": [
            {
                "symbolic": c.symbolic_ode,
                "concrete": c.concrete_ode,
                "order": c.order,
                "n_switches": c.n_switches,
                "complexity": c.complexity,
                "dot_rmse": c.dot_rmse,
                "y_min": c.y_min,
                "score": c.score,
            }
            for c in res.pareto_odes
        ],
        "frames": [
            {
                "gen": fr.gen,
                "story": fr.story,
                "k": fr.active_k,
                "ev": fr.event,
                "note": fr.note,
                "sym": fr.ode_symbolic,
                "con": fr.ode_concrete,
                "ord": fr.order,
                "sw": fr.n_switches,
                "comp": fr.complexity,
                "rmse": fr.dot_rmse,
                "loss": fr.loss,
                "ts": fr.ts,
                "ys": fr.ys,
                "ots": fr.overshoot_ts,
                "oys": fr.overshoot_ys,
                "sw_taus": fr.sw_taus,
                "trees": fr.tree_dicts,
            }
            for fr in res.frames
        ],
    }


def run_gauntlet_morphogenesis(
    cfg: MorphConfig,
    *,
    replay_out: Path | None = None,
    studio_out: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Two-Story Symbolic ODE Morphogenesis across all 6 Gauntlet curves."""
    t0 = time.perf_counter()
    cases = build_gauntlet()
    grid_render = np.linspace(0.0, 1.0, 96, dtype=np.float64)
    report: list[dict[str, Any]] = []
    replay_cases: list[dict[str, Any]] = []

    for c in cases:
        tc = time.perf_counter()
        res = evolve_from_gauge(c.gauge, cfg)
        dt = time.perf_counter() - tc

        _, base_m = score_baselines_on_case(c)
        bases_r = evaluate_baselines(c.gauge, grid_render)
        m_had = score_trajectory_on_case(c, res.winner_traj, "Hadron ODE")

        report.append(
            {
                "id": c.id,
                "title": c.title,
                "symbolic_ode": res.winner.to_symbolic_str(),
                "complexity": round(res.winner.complexity(), 1),
                "story1_gens": res.story1_gens,
                "story2_gens": res.story2_gens,
                "elapsed_s": round(dt, 2),
                "hadron": m_had.__dict__,
                "baselines": {k: v.__dict__ for k, v in base_m.items()},
                "pareto": [p.symbolic_ode for p in res.pareto_odes[:4]],
            }
        )

        yt_r = (
            np.interp(grid_render, c.grid, c.y_true) if c.y_true is not None else None
        )
        replay_cases.append(
            _serialize_morph_case(
                c.id,
                c.title,
                c.subtitle,
                res,
                grid_render,
                y_true_grid=yt_r,
                baselines_render={
                    k: [round(float(v), 4) for v in bc.f] for k, bc in bases_r.items()
                },
                metrics={
                    "hadron": m_had.__dict__,
                    "cubic": base_m["cubic"].__dict__,
                    "pchip": base_m["pchip"].__dict__,
                    "helium": base_m["helium"].__dict__,
                },
            )
        )
        if verbose:
            print(
                f"[{c.id:12s}] ({dt:4.1f}s | S1={res.story1_gens:2d}g S2={res.story2_gens:2d}g) "
                f"hidRMSE={m_had.hidden_rmse:.4f} | ODE: {res.winner.to_symbolic_str()}",
                flush=True,
            )

    replay = {
        "version": "hadron-symbolic-ode-morph-v4",
        "grid": [round(float(x), 5) for x in grid_render],
        "cases": replay_cases,
    }
    if replay_out is not None:
        replay_out.parent.mkdir(parents=True, exist_ok=True)
        replay_out.write_text(json.dumps(replay), encoding="utf-8")
    if studio_out is not None and replay_out is not None:
        render_evolution_studio(replay_out, studio_out)

    return {
        "replay": replay,
        "report": report,
        "elapsed_s": time.perf_counter() - t0,
    }


def format_report_table(report: list[dict[str, Any]]) -> str:
    lines = [
        (
            f"{'Case':13s} | {'Metric':8s} | {'Hadron':>8s} | {'Cubic':>8s} | "
            f"{'PCHIP':>8s} | {'Helium':>8s} | Discovered Symbolic ODE"
        ),
        "-" * 108,
    ]
    for row in report:
        h = row["hadron"]
        b = row["baselines"]
        ode = str(row["symbolic_ode"])
        lines.append(
            f"{row['id']:13s} | {'hidRMSE':8s} | {h['hidden_rmse']:8.4f} | "
            f"{b['cubic']['hidden_rmse']:8.4f} | {b['pchip']['hidden_rmse']:8.4f} | "
            f"{b['helium']['hidden_rmse']:8.4f} | {ode}"
        )
        if h["true_rmse"] is not None:
            lines.append(
                f"{'':13s} | {'trueRMSE':8s} | {h['true_rmse']:8.4f} | "
                f"{b['cubic']['true_rmse']:8.4f} | {b['pchip']['true_rmse']:8.4f} | "
                f"{b['helium']['true_rmse']:8.4f} |"
            )
    return "\n".join(lines)


def _load_csv_xy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts: list[float] = []
    ys: list[float] = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals = list(row.values())
            if len(vals) >= 2 and vals[0] != "" and vals[1] != "":
                ts.append(float(vals[0]))
                ys.append(float(vals[1]))
    return np.asarray(ts, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Optional single CSV (t, y) file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/hadron_v4"),
        help="Output directory for replay JSON and live Evolution Studio HTML.",
    )
    args = parser.parse_args(argv)
    cfg = MorphConfig(seed=args.seed)

    if args.csv is not None:
        t, y = _load_csv_xy(args.csv)
        g = make_gauge(t, y, name=args.csv.stem)
        res = evolve_from_gauge(g, cfg)
        print(f"Winner Symbolic ODE: {res.winner.to_symbolic_str()}")
        print("Pareto Symbolic ODE Candidates (ready for Stage II fitting):")
        for idx, c in enumerate(res.pareto_odes, 1):
            print(f"  {idx}. [comp={c.complexity:4.1f}, rmse={c.dot_rmse:.4f}] {c.symbolic_ode}")
        return 0

    replay_path = args.out_dir / "morph_replay.json"
    studio_path = args.out_dir / "evolution_studio.html"
    out = run_gauntlet_morphogenesis(
        cfg, replay_out=replay_path, studio_out=studio_path, verbose=True
    )
    print("\n=== HADRON TWO-STORY SYMBOLIC ODE MORPHOGENESIS vs BASELINES ===")
    print(format_report_table(out["report"]))
    print(f"\nSaved replay -> {replay_path}")
    print(f"Saved studio -> {studio_path}")
    print(f"Total time   -> {out['elapsed_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
