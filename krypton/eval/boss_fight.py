"""Boss-Fight Benchmark for trained Krypton v3: Known shapes, Repressilator, and Real PK."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from krypton.grammar.eval_ast import eval_basis_columns
from krypton.legacy_v4.model import KryptonModel
from krypton.legacy_v4.pipeline import run_krypton

ROOT = Path(__file__).resolve().parents[2]
DATA_REAL = ROOT / "data" / "real"
PK_SETS = {
    "Theoph": ("Subject", "Time", "conc"),
    "Indometh": ("Subject", "time", "conc"),
    "Remifentanil": ("Subject", "Time", "conc"),
}


def _load_pk(name: str):
    sub_col, t_col, y_col = PK_SETS[name]
    by: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with (DATA_REAL / f"{name}.csv").open() as f:
        for row in csv.DictReader(f):
            try:
                by[row[sub_col]].append((float(row[t_col]), float(row[y_col])))
            except ValueError:
                continue
    for sid in sorted(by, key=lambda k: int(k)):
        pts = sorted(by[sid], key=lambda p: p[0])
        # Deduplicate repeated times by keeping first exact observation
        clean = []
        for tv, yv in pts:
            if not clean or tv > clean[-1][0]:
                clean.append((tv, yv))
        t, y = zip(*clean, strict=True)
        yield f"{name}-S{sid}", np.asarray(t, float), np.asarray(y, float)


def _predict_at(out, t_query: float) -> float:
    rail = out.rail
    fit = out.best.fit
    tau = np.array([(t_query - rail.t_min) / rail.t_span], dtype=np.float64)
    phi, _ = eval_basis_columns(fit.ast, fit.theta, tau, t_dense=fit.t_dense)
    y_box = float((phi @ fit.coefs)[0])
    return rail.y_min + rail.y_span * y_box


def run_boss_fight(checkpoint: Path, out_dir: Path, beam_width: int = 8, max_pk_per_set: int = 0) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = KryptonModel(
        d_model=cfg.get("d_model", 128),
        d_state=cfg.get("d_state", 64),
        n_layers=cfg.get("n_layers", 4),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"checkpoint": str(checkpoint), "pk": {}, "repressilator_synth": {}}

    # 1. Synthetic Asymmetric Repressilator (30 dots, 0..500)
    t_rep = np.linspace(0.0, 500.0, 30)
    tau = t_rep / 500.0
    y_rep = 40.0 + 600.0 * (1.0 - 0.45 * np.exp(-4.0 * tau)) * np.exp(
        1.6 * np.sin(2 * np.pi * 4.1 * tau - 1.2) + 0.45 * np.sin(4 * np.pi * 4.1 * tau + 0.5)
    )
    t0 = time.perf_counter()
    rep_out = run_krypton(t_rep, y_rep, model, beam_width=beam_width, n_starts=64)
    rep_sec = time.perf_counter() - t0
    report["repressilator_synth"] = {
        "ast": rep_out.best.fit.ast.pretty(),
        "dot_rmse": rep_out.best.fit.dot_rmse,
        "rail_rmse": rep_out.best.fit.rail_rmse,
        "e_obs_ride": rep_out.best.e_obs_ride,
        "k_honest": rep_out.best.k_honest,
        "seconds": round(rep_sec, 2),
        "charged_runes": rep_out.predicted_charged_runes[:20],
    }
    print(f"[Repressilator synth] {rep_out.best.fit.ast.pretty()} | dot_rmse={rep_out.best.fit.dot_rmse:.4f} | {rep_sec:.2f}s")

    # 2. Real PK quartile hidden-dot benchmark (matching Argon's eval protocol)
    for name in PK_SETS:
        errs = []
        times = []
        trees = []
        for s_idx, (sid, t, y) in enumerate(_load_pk(name)):
            if max_pk_per_set and s_idx >= max_pk_per_set:
                break
            n = len(t)
            if n < 6:
                continue
            for q in (0.25, 0.50, 0.75):
                hide = int(np.clip(round(q * (n - 1)), 1, n - 2))
                mask = np.ones(n, dtype=bool)
                mask[hide] = False
                t_seen, y_seen = t[mask], y[mask]
                y_span = max(float(np.ptp(y_seen)), 1e-12)
                t0 = time.perf_counter()
                res = run_krypton(t_seen, y_seen, model, beam_width=beam_width, n_starts=48)
                dt = time.perf_counter() - t0
                pred = _predict_at(res, float(t[hide]))
                err = abs(pred - float(y[hide])) / y_span
                errs.append(err)
                times.append(dt)
                trees.append(res.best.fit.ast.pretty())
        report["pk"][name] = {
            "cases": len(errs),
            "median_hidden_dot_err": float(np.median(errs)) if errs else None,
            "median_seconds": float(np.median(times)) if times else None,
            "sample_trees": trees[:6],
        }
        print(
            f"[PK {name:12s}] cases={len(errs):3d} | "
            f"median_err={np.median(errs):.4f} | median_time={np.median(times):.2f}s"
        )

    (out_dir / "boss_fight.json").write_text(json.dumps(report, indent=2))
    print(f"Saved report -> {out_dir / 'boss_fight.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("models/krypton_v3.pt"))
    ap.add_argument("--out", type=Path, default=Path("out/boss_fight"))
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--max-pk-per-set", type=int, default=0)
    args = ap.parse_args()
    run_boss_fight(args.checkpoint, args.out, beam_width=args.beam, max_pk_per_set=args.max_pk_per_set)


if __name__ == "__main__":
    main()
