"""Generate evidence worksheets for every frontier Rune, save JSONL, print kind x label tables.

Usage: uv run python eval/make_evidence_worksheets.py [n_curves] [seed] [out] [rune ...]
"""

import collections
import json
import sys
import time
from pathlib import Path

from src.gen import frontier_runes
from src.gen.labeler.worksheets import WorksheetKind, generate_evidence_worksheets

n_curves = int(sys.argv[1]) if len(sys.argv) > 1 else 8
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
out = Path(sys.argv[3] if len(sys.argv) > 3 else "out/evidence_worksheets.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)

kinds = list(WorksheetKind)
only = sys.argv[4:]
totals: collections.Counter[tuple[str, str]] = collections.Counter()
print(f"{n_curves} curves per Rune, seed {seed}, delta 4 (expected AICc margin)")
print("cells: rune/underdetermined/invalid counts per worksheet kind")
print(f"{'target':20s} {'sec':>5s} " + " ".join(f"{k.value:>13s}" for k in kinds))
with out.open("w", encoding="utf-8") as fh:
    for r in [x for x in frontier_runes() if not only or x.key in only]:
        t0 = time.time()
        sheets = generate_evidence_worksheets(r, n_curves, seed=seed)
        cnt: collections.Counter[tuple[str, str]] = collections.Counter()
        for w in sheets:
            cnt[(w.kind.value, w.label.value)] += 1
            totals[(w.kind.value, w.label.value)] += 1
            fh.write(json.dumps(w.to_dict(), separators=(",", ":")) + "\n")

        def cell(k: WorksheetKind, c: collections.Counter[tuple[str, str]] = cnt) -> str:
            v = [c[(k.value, lab)] for lab in ("rune", "underdetermined", "invalid")]
            return "-" if sum(v) == 0 else "/".join(map(str, v))

        row = " ".join(f"{cell(k):>13s}" for k in kinds)
        print(f"{r.key:20s} {time.time() - t0:5.0f} {row}", flush=True)


def tot(k: WorksheetKind) -> str:
    v = [totals[(k.value, lab)] for lab in ("rune", "underdetermined", "invalid")]
    return "-" if sum(v) == 0 else "/".join(map(str, v))


print(f"{'ALL':20s} {'':>5s} " + " ".join(f"{tot(k):>13s}" for k in kinds))
print(out)
