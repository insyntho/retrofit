"""Per-Type evidence summary from an evidence-worksheet JSONL (evidence log E-007).

For each target Type: how often a curve is separable at all, the size of the exact evidence
box, and which rival is binding (smallest margin) at the exact box or blocks separation.
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1] if len(sys.argv) > 1 else "out/evidence_worksheets.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
by_target: dict[str, list[dict]] = collections.defaultdict(list)
for r in rows:
    key = r["target-rune"]["key"] if "target-rune" in r else r["target"]
    by_target[key].append(r)


def binding(margins: dict[str, float | None]) -> str:
    vals = {k: (-np.inf if v is None else v) for k, v in margins.items()}
    return min(vals, key=lambda k: vals[k])


print(
    f"{'target':17s} {'separable':>9s} {'dots':>5s} {'width':>6s}  binding rival (exact) | blocker"
)
for t, rs in by_target.items():
    exact = [r for r in rs if r["kind"] == "exact"]
    nonsep = [r for r in rs if r["kind"] == "non-separable"]
    n = len(exact) + len(nonsep)
    dots = np.median([r["box"]["dots"] for r in exact]) if exact else float("nan")
    width = (
        np.median([r["box"]["time-end"] - r["box"]["time-start"] for r in exact])
        if exact
        else float("nan")
    )
    bind = collections.Counter(binding(r["margins"]) for r in exact)
    block = collections.Counter(binding(r["margins"]) for r in nonsep)
    b1 = ", ".join(f"{k} x{v}" for k, v in bind.most_common())
    b2 = ", ".join(f"{k} x{v}" for k, v in block.most_common())
    print(f"{t:17s} {len(exact):>4d}/{n:<4d} {dots:5.0f} {width:6.2f}  {b1 or '-'} | {b2 or '-'}")
