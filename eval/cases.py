"""The hidden-dot test cases, written once to JSON so every method sees the same ones.

    python -m eval.cases --out eval/cases.json

Each case is a series of exact dots and one interior dot to hide. A method sees the other
dots and predicts the hidden value; the error is |prediction - truth| / value range of the
dots it saw. Three dots are hidden per series, at the quartiles of the interior.

Series:
  PK        the 83 real curves in data/real (Theoph 12, Indometh 6, Remifentanil 65),
            origin rule applied ((0, 0) added when the data starts after 0)
  BioModels the dense curves in data/biomodels, sampled at n random times (ends included)
            for n in (15, 20, 30) and two seeds
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from argon.pipeline import with_origin
from argon.series import from_arrays

ROOT = Path(__file__).resolve().parents[1]
PK = {
    "Theoph": ("Subject", "Time", "conc"),
    "Indometh": ("Subject", "time", "conc"),
    "Remifentanil": ("Subject", "Time", "conc"),
}
SIZES = (15, 20, 30)
SEEDS = (0, 1)


def pk_series():
    for name, (sub, tc, vc) in PK.items():
        by = defaultdict(list)
        for r in csv.DictReader((ROOT / "data" / "real" / f"{name}.csv").open()):
            try:
                by[r[sub]].append((float(r[tc]), float(r[vc])))
            except ValueError:
                continue
        for s in sorted(by, key=int):
            t, y = zip(*by[s], strict=True)
            yield "PK", with_origin(from_arrays(t, y, f"{name}-S{s}"))


def biomodel_series():
    for path in sorted((ROOT / "data" / "biomodels").glob("*.csv")):
        t, y = np.loadtxt(path, delimiter=",", skiprows=1).T
        for n in SIZES:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                ts = np.sort(np.r_[t[0], t[-1], rng.uniform(t[0], t[-1], n - 2)])
                yield "BioModels", from_arrays(ts, np.interp(ts, t, y), f"{path.stem}-n{n}-s{seed}")


def hidden(n: int) -> list[int]:
    return sorted({int(round(q * (n - 1))) for q in (0.25, 0.5, 0.75)} - {0, n - 1})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "cases.json")
    args = ap.parse_args(argv)
    cases = []
    for group, s in [*pk_series(), *biomodel_series()]:
        for k in hidden(s.n):
            cases.append(
                {
                    "id": f"{s.name}-h{k}",
                    "group": group,
                    "series": s.name,
                    "t": s.t.tolist(),
                    "y": s.y.tolist(),
                    "hide": k,
                }
            )
    args.out.write_text(json.dumps(cases))
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
