"""Local ODEBench ablation: same trajectories as modal_odebench, different Stage-II shortlists.

Modes: oracle (current: Stage-I top-2 + true family appended), noracle (Stage-I top-2 only),
full (whole catalog, no Stage I), random2 (two random families). If noracle ~ random2, Stage I
is not helping; if full ~ oracle, the dot fit is doing the work.

Usage: uv run python eval/odebench_ablation.py oracle,noracle,full,random2 1
"""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
from unittest.mock import MagicMock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.modules["modal"] = MagicMock()
import eval.modal_odebench as M

SRC = open(str(Path(__file__).with_name("modal_odebench.py"))).read()
OLD = """            shortlist = [catalog[name] for name in ranked[:2] if name in catalog]
            if expected is not None and expected in catalog and catalog[expected] not in shortlist:
                shortlist.append(catalog[expected])"""
assert OLD in SRC
NEW = """            _mode = task["mode"]
            if _mode == "full":
                shortlist = list(catalog.values())
            elif _mode == "random2":
                _r = np.random.default_rng(task["seed"] + 7 * eq["id"] + species + n_pins)
                shortlist = [catalog[n] for n in _r.choice(sorted(catalog), 2, replace=False)]
            else:
                shortlist = [catalog[name] for name in ranked[:2] if name in catalog]
                if _mode == "oracle" and expected is not None and expected in catalog and catalog[expected] not in shortlist:
                    shortlist.append(catalog[expected])"""
ns = M.__dict__
# simpler: exec the whole patched function text
start = SRC.index("def _run_trajectory"); end = SRC.index("@app.function", start)
exec(SRC[start:end].replace(OLD, NEW), ns)
run = ns["_run_trajectory"]

def work(task):
    try:
        rows = run(task)
    except Exception as e:
        rows = [{"error": repr(e), "system": task["equation"]["id"]}]
    for r in rows: r["mode"] = task["mode"]
    return rows

if __name__ == "__main__":
    modes = sys.argv[1].split(",")
    dims = {int(d) for d in sys.argv[2].split(",")}
    eqs = [e for e in M._load_equations() if e["dim"] in dims]
    tasks = [{"equation": e, "const_idx": c, "init_idx": i, "pins": (6, 11), "noise": 0.025, "seed": 7, "mode": m}
             for m in modes for e in eqs for c in range(len(e["consts"])) for i in range(len(e["init"]))]
    t0 = time.time(); rows = []
    with Pool(4) as p:
        for rr in p.imap_unordered(work, tasks):
            rows.extend(rr)
    print(f"{len(tasks)} tasks, {time.time()-t0:.0f}s", flush=True)
    out = f"/tmp/odebench_ablation_rows_{'_'.join(modes)}_d{'-'.join(map(str,sorted(dims)))}.json"
    json.dump(rows, open(out, "w"))
    for m in modes:
        print(f"\n########## MODE {m}")
        M._summarize([r for r in rows if r.get("mode") == m], (6, 11), 0.025)
