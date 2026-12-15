"""Runs ON the Colab VM (sent there by scripts/colab_bench.sh via `colab exec -f`). Don't run it locally.

Benches models/krypton_two_level_gpu.pt on the full sparse eval split (seed 20261213, 449 cases) and the real PK
hidden-dot protocol (249 cases), using every CPU core. Same protocol as gallery/krypton-two-level/REPORT.md,
with KR_START=none (no auto t=0 dot) so it compares like-for-like with that report. Rows -> /content/out/bench.jsonl
"""

import os
import subprocess
import sys
import threading
import time

os.chdir("/content")
subprocess.run(["rm", "-rf", "/content/krypton_src"], check=True)
os.makedirs("/content/krypton_src", exist_ok=True)
subprocess.run(["tar", "xzf", "/content/krypton_src.tgz", "-C", "/content/krypton_src"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy>=1.14", "numpy>=2.0"], check=True)
os.makedirs("/content/out", exist_ok=True)

WORKER = r'''
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import torch; torch.set_num_threads(1)
from krypton.eval import two_level_bench as B
from krypton.eval.sparse_bench import all_cases
part, nparts = int(sys.argv[1]), int(sys.argv[2])
jobs = [(c, "sparse") for c in all_cases()] + [(c, "pk") for c in B.pk_cases()]
go = B._engine("two_level", "models/krypton_two_level_gpu.pt")
with open(f"/content/out/bench_p{part}.jsonl", "w") as f:
    for i, (c, kind) in enumerate(jobs):
        if i % nparts != part: continue
        try:
            row = B.run_case(c, go, kind)
        except Exception as e:
            row = {"id": c["id"], "error": repr(e)}
        row["bench"] = kind
        for k in ("kind", "axis", "set"):
            if k in c: row[k] = c[k]
        f.write(json.dumps(row) + "\n"); f.flush()
print("part", part, "done", flush=True)
'''
open("/content/worker.py", "w").write(WORKER)
n = os.cpu_count() or 4
env = dict(os.environ, PYTHONPATH="/content/krypton_src", KR_START="none", OMP_NUM_THREADS="1")
ps = [subprocess.Popen([sys.executable, "/content/worker.py", str(i), str(n)], cwd="/content/krypton_src", env=env)
      for i in range(n)]
t0 = time.time()
TOTAL = 449 + 249


def heartbeat():
    while any(p.poll() is None for p in ps):
        time.sleep(30)
        done = 0
        for i in range(n):
            try:
                done += sum(1 for _ in open(f"/content/out/bench_p{i}.jsonl"))
            except OSError:
                pass
        print(f"  {done}/{TOTAL} cases, {(time.time() - t0) / 60:.0f} min, {n} cores", flush=True)


threading.Thread(target=heartbeat, daemon=True).start()
codes = [p.wait() for p in ps]
with open("/content/out/bench.jsonl", "w") as out:
    for i in range(n):
        out.write(open(f"/content/out/bench_p{i}.jsonl").read())
print("exit codes", codes, flush=True)
