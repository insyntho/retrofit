"""Generate evidence worksheets for every Type, save JSONL, print kind x label tables.

Usage: uv run python scripts/make_evidence_worksheets.py [n_curves] [seed] [out] [type ...]
"""

import collections
import json
import sys
import time
from pathlib import Path

from retrofit.generator import VALID_SHAPE_TYPES
from retrofit.labeler.worksheets import WorksheetKind, generate_evidence_worksheets

n_curves = int(sys.argv[1]) if len(sys.argv) > 1 else 8
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
out = Path(sys.argv[3] if len(sys.argv) > 3 else "out/evidence_worksheets.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)

kinds = list(WorksheetKind)
only = sys.argv[4:]
totals: collections.Counter[tuple[str, str]] = collections.Counter()
print(f"{n_curves} curves per Type, seed {seed}, delta 4 (expected AICc margin)")
print("cells: type/underdetermined/invalid counts per worksheet kind")
print(f"{'target':17s} {'sec':>5s} " + " ".join(f"{k.value:>13s}" for k in kinds))
with out.open("w", encoding="utf-8") as fh:
    for t in [x for x in VALID_SHAPE_TYPES if not only or x.value in only]:
        t0 = time.time()
        sheets = generate_evidence_worksheets(t, n_curves, seed=seed)
        cnt: collections.Counter[tuple[str, str]] = collections.Counter()
        for w in sheets:
            cnt[(w.kind.value, w.label.value)] += 1
            totals[(w.kind.value, w.label.value)] += 1
            fh.write(json.dumps(w.to_dict(), separators=(",", ":")) + "\n")

        def cell(k: WorksheetKind, c: collections.Counter[tuple[str, str]] = cnt) -> str:
            v = [c[(k.value, lab)] for lab in ("type", "underdetermined", "invalid")]
            return "-" if sum(v) == 0 else "/".join(map(str, v))

        row = " ".join(f"{cell(k):>13s}" for k in kinds)
        print(f"{t.value:17s} {time.time() - t0:5.0f} {row}", flush=True)


def tot(k: WorksheetKind) -> str:
    v = [totals[(k.value, lab)] for lab in ("type", "underdetermined", "invalid")]
    return "-" if sum(v) == 0 else "/".join(map(str, v))


print(f"{'ALL':17s} {'':>5s} " + " ".join(f"{tot(k):>13s}" for k in kinds))
print(out)
