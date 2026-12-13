"""Summarize sparse_run jsonl: medians per axis/kind/class, W/L, beam recall at .005/.01, floor decomposition."""
import json
import sys
from collections import defaultdict

import numpy as np


def med(v):
    v = [x for x in v if x == x]
    return float(np.median(v)) if v else float("nan")


def summarize(rows, by=("axis", "kind")):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in by)].append(r)
    out = {}
    for key, rs in sorted(g.items()):
        k_ = np.array([r["err_krypton"] for r in rs]); s_ = np.array([r["err_spline"] for r in rs])
        n_ = np.array([r.get("err_neon", np.nan) for r in rs]); o_ = np.array([r["beam_oracle"] for r in rs])
        d = {"N": len(rs), "krypton": med(k_), "spline": med(s_), "neon": med(n_), "beam_oracle": med(o_),
             "kr_wins_vs_spline": int(np.nansum(k_ < s_)),
             "kr_le_.005": float(np.mean(k_ <= .005)), "spline_le_.005": float(np.mean(s_ <= .005)),
             "beam_recall_.005": float(np.mean(o_ <= .005)), "beam_recall_.01": float(np.mean(o_ <= .01))}
        dr = [min((b.get("err_dense_refit", np.nan) for b in r["beam"]), default=np.nan) for r in rs]
        if any(x == x for x in dr):
            d["beam_trees_dense_refit"] = med(dr)
            d["beam_trees_can_draw_.005"] = float(np.nanmean(np.array(dr) <= .005))
        out["/".join(key)] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    by = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("axis", "kind")
    for k, v in summarize(rows, by).items():
        print(k, v)
