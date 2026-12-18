"""End-to-end Stage I + Stage II verification benchmark on example and real PK datasets.

Usage:
    uv run python -m eval.verify_helium [--max-per-set 5] [--checkpoint models/helium.pt]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from lib.gauge import GaugeSlice
from src.flow.stage.symbolic import ingest
from src.pipeline.run import run_full

_REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_EXAMPLES_DIR: Path = _REPO_ROOT / "data" / "examples"
_REAL_DIR: Path = _REPO_ROOT / "data" / "real"

REAL_SETS: dict[str, tuple[str, str, str]] = {
    "Theoph": ("Subject", "Time", "conc"),
    "Indometh": ("Subject", "time", "conc"),
    "Remifentanil": ("Subject", "Time", "conc"),
}


def _iter_examples() -> Iterator[tuple[str, GaugeSlice]]:
    for csv_path in sorted(_EXAMPLES_DIR.glob("*.csv")):
        yield "examples", ingest.load_csv(csv_path)


def _iter_real_set(name: str, max_per_set: int) -> Iterator[tuple[str, GaugeSlice]]:
    sub_col, time_col, val_col = REAL_SETS[name]
    csv_path = _REAL_DIR / f"{name}.csv"
    by_sub: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                by_sub[row[sub_col]].append((float(row[time_col]), float(row[val_col])))
            except (KeyError, ValueError):
                continue

    ordered_keys = sorted(by_sub.keys(), key=lambda k: int(k) if k.isdigit() else k)
    if max_per_set > 0:
        ordered_keys = ordered_keys[:max_per_set]

    for key in ordered_keys:
        pts = sorted(by_sub[key], key=lambda pair: pair[0])
        t_arr = np.array([p[0] for p in pts], dtype=np.float64)
        y_arr = np.array([p[1] for p in pts], dtype=np.float64)
        yield name, ingest.from_arrays(
            t_arr,
            y_arr,
            name=f"{name}-S{key}",
            columns=(time_col, val_col),
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage I + Stage II across examples and real PK datasets and print summary table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-set",
        type=int,
        default=0,
        help="Maximum subjects per real dataset (0 = all subjects).",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional trained Helium .pt path.")
    parser.add_argument(
        "--out",
        default=None,
        help="Optional directory to save per-series reports.",
    )
    parser.add_argument("--symbolic-only", action="store_true", help="Skip Stage II fitting.")
    args = parser.parse_args(argv)

    series_stream: list[tuple[str, GaugeSlice]] = list(_iter_examples())
    for ds_name in REAL_SETS:
        series_stream.extend(_iter_real_set(ds_name, args.max_per_set))

    header = (
        f"{'Series':20s} {'N':>3s} {'Switch':>8s} {'NextT':>7s} {'+N':>3s} "
        f"{'Stage I Eq0':32s} {'Stage II Best':22s} {'NRMSE':>7s} {'EqOK':>5s}"
    )
    print(header)
    print("-" * len(header))

    by_dataset: dict[str, list[dict[str, object]]] = defaultdict(list)

    for ds_name, gauge in series_stream:
        out_dir = (Path(args.out) / ds_name / gauge.name) if args.out else None
        res = run_full(
            gauge,
            out=out_dir,
            checkpoint=args.checkpoint,
            verify=not args.symbolic_only,
        )
        est = res["handoff"]
        ver = res["verification"]

        eq0_trees = (
            ", ".join(m["tree"] for m in est.equivalence_classes[0]["members"][:3])
            if est.equivalence_classes
            else "none"
        )
        if len(eq0_trees) > 32:
            eq0_trees = eq0_trees[:29] + "..."

        switch_str = (
            ",".join(f"{k:.2f}" for k in est.kink_taus) if est.is_switched else "-"
        )
        t_next = est.plan["t_next_candidates"][0]["t"] if est.plan["t_next_candidates"] else 0.0
        extra_n = int(est.plan["est_extra_n"])

        if ver is not None:
            best_tree = ver.best.fit.tree
            if len(best_tree) > 22:
                best_tree = best_tree[:19] + "..."
            nrmse_str = f"{ver.best.raw_nrmse:.4f}"
            eq_ok_str = "YES" if ver.equivalence_verified else "NO"
            by_dataset[ds_name].append(
                {
                    "nrmse": ver.best.raw_nrmse,
                    "switched": est.is_switched,
                    "eq_ok": ver.equivalence_verified,
                }
            )
        else:
            best_tree = "-"
            nrmse_str = "-"
            eq_ok_str = "-"
            by_dataset[ds_name].append(
                {"nrmse": float("nan"), "switched": est.is_switched, "eq_ok": False}
            )

        print(
            f"{gauge.name:20s} {gauge.n_raw:3d} {switch_str:>8s} {t_next:7.3g} {extra_n:3d} "
            f"{eq0_trees:32s} {best_tree:22s} {nrmse_str:>7s} {eq_ok_str:>5s}"
        )

    print("\nDataset Summary:")
    print(f"{'Dataset':16s} {'Count':>6s} {'Switched':>9s} {'Med NRMSE':>10s} {'EqVerified':>11s}")
    print("-" * 58)
    for ds_name, items in by_dataset.items():
        n_cnt = len(items)
        n_sw = sum(1 for r in items if bool(r["switched"]))
        nrmses = [float(r["nrmse"]) for r in items if np.isfinite(float(r["nrmse"]))]
        med_nrmse = f"{float(np.median(nrmses)):.4f}" if nrmses else "-"
        eq_rate = (
            f"{sum(1 for r in items if bool(r['eq_ok']))}/{n_cnt}"
            if nrmses
            else "-"
        )
        print(f"{ds_name:16s} {n_cnt:6d} {n_sw:9d} {med_nrmse:>10s} {eq_rate:>11s}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
