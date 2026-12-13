"""Neon on the same hidden-dot cases (run from a neon checkout; argon never imports neon).

python neon_baseline.py NEON_ROOT CASES_JSON OUT_JSONL
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

root, cases, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root))
from src.flow.stage.symbolic.preprocess import from_arrays  # noqa: E402
from src.pipeline.run import run  # noqa: E402

done = set()
if out.exists():
    done = {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()}
with out.open("a") as f:
    for c in json.loads(cases.read_text()):
        if c["id"] in done:
            continue
        t, y, k = np.array(c["t"]), np.array(c["y"]), c["hide"]
        s = from_arrays(np.delete(t, k), np.delete(y, k), c["series"])
        t0 = time.perf_counter()
        try:
            r = run(s, None, str(root / "models" / "reader_neon.pt"))
            fit = r["choice"].best.fit
            pred = float(s.to_y(fit(np.array([(t[k] - s.t0) / s.T])))[0])
            tree = r["choice"].best.candidate.template.tree
        except Exception as e:  # report, never hide
            pred, tree = float("nan"), f"error: {e}"
        f.write(
            json.dumps(
                {
                    "id": c["id"],
                    "neon": pred,
                    "err_neon": abs(pred - y[k]) / s.Y,
                    "neon_tree": tree,
                    "neon_seconds": time.perf_counter() - t0,
                }
            )
            + "\n"
        )
        f.flush()
