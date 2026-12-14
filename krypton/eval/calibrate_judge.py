"""Pick the Stage II judge variant on the CALIBRATION split only (base_seed 777), never on the eval split.

python -m krypton.eval.calibrate_judge CALIB.jsonl [EVAL.jsonl]
Objective: mean log10 dense error of the picked tree (robust to blow-ups, rewards getting close to truth).
With EVAL.jsonl it also re-picks the eval rows under each variant (report only; the choice is fixed by calib).
"""
import json
import sys

import numpy as np

from krypton.stage2.optimisation.judge import JUDGE_VARIANTS


def pick(row, variant):
    key = JUDGE_VARIANTS[variant]
    cands = [b for b in row["beam"] if "loo_int" in b]
    if not cands:
        return row["err_krypton"]
    best = min(cands, key=lambda b: (key(b), b["k"]))
    return best["err"]


def table(rows):
    out = {}
    for v in JUDGE_VARIANTS:
        e = np.array([pick(r, v) for r in rows], float)
        e = np.where(np.isfinite(e), e, 10.0)
        out[v] = {"mean_log10": float(np.mean(np.log10(np.maximum(e, 1e-6)))), "median": float(np.median(e)),
                  "le_.005": float(np.mean(e <= .005))}
    return out


if __name__ == "__main__":
    cal = [json.loads(l) for l in open(sys.argv[1])]
    t = table(cal)
    for v, d in t.items():
        print("calib", v, {k: round(x, 4) for k, x in d.items()})
    print("CHOSEN:", min(t, key=lambda v: t[v]["mean_log10"]))
    if len(sys.argv) > 2:
        ev = [json.loads(l) for l in open(sys.argv[2])]
        for v, d in table(ev).items():
            print("eval ", v, {k: round(x, 4) for k, x in d.items()})
