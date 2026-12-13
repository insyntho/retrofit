"""Summarise the hidden-dot test: argon vs neon vs the spline.

    python -m eval.report            # reads eval/results/{argon,neon}.jsonl

neon.jsonl comes from eval/results/neon_baseline.py, run in a neon checkout (argon never
imports neon). Errors are |prediction - truth| / range of the seen dots.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def load(name: str) -> dict[str, dict]:
    path = RESULTS / f"{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def table(rows: list[dict]) -> dict:
    a = np.array([r["err_argon"] for r in rows])
    s = np.array([r["err_spline"] for r in rows])
    n = np.array([r.get("err_neon", np.nan) for r in rows])
    comp = [r for r in rows if r["answer"] is not None]
    ok = np.isfinite(n)
    return {
        "cases": len(rows),
        "median err argon": float(np.median(a)),
        "median err spline": float(np.median(s)),
        "median err neon": float(np.median(n[ok])) if ok.any() else None,
        "mean err argon": float(a.mean()),
        "mean err spline": float(s.mean()),
        "mean err neon": float(n[ok].mean()) if ok.any() else None,
        "argon beats spline": float(np.mean(a < s - 1e-9)),
        "argon ties spline": float(np.mean(np.abs(a - s) <= 1e-9)),
        "argon beats neon": float(np.mean(a[ok] < n[ok])) if ok.any() else None,
        "compressed (tree found)": len(comp) / len(rows),
        "median numbers / literal (tree found)": float(
            np.median([r["cost"] / r["literal_cost"] for r in comp])
        )
        if comp
        else None,
        "median err argon (tree found)": float(np.median([r["err_argon"] for r in comp]))
        if comp
        else None,
        "median err spline (same cases)": float(np.median([r["err_spline"] for r in comp]))
        if comp
        else None,
        "search finished in budget": float(np.mean([r["search_finished"] for r in rows])),
    }


def main() -> None:
    argon, neon = load("argon"), load("neon")
    rows = []
    for i, r in argon.items():
        if "error" in r:
            continue
        rows.append({**r, **{k: v for k, v in neon.get(i, {}).items() if k != "id"}})
    errors = [i for i, r in argon.items() if "error" in r]
    out = {"errors": errors}
    for group in ("PK", "BioModels"):
        sub = [r for r in rows if r["group"] == group]
        if sub:
            out[group] = table(sub)
    for prefix in (
        "Theoph",
        "Indometh",
        "Remifentanil",
        "BIOMD0000000001",
        "BIOMD0000000005",
        "BIOMD0000000010",
        "BIOMD0000000012",
        "BIOMD0000000021",
    ):
        sub = [r for r in rows if r["series"].startswith(prefix)]
        if sub:
            out[prefix] = table(sub)
    print(json.dumps(out, indent=1))
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
