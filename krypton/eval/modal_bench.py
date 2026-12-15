"""Bench models/krypton_two_level_gpu.pt on Modal: sparse eval split (449) + real PK hidden-dot (249), 1 CPU each,
fanned out over up to 100 containers. Same protocol as gallery/krypton-two-level/REPORT.md (KR_START=none).

modal run krypton/eval/modal_bench.py --out bench.jsonl
"""
import json

import modal

app = modal.App("retrofit-krypton-railbench")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.0", "scipy>=1.14")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
    .env({"KR_START": "none", "KR_STAGE2": "rail", "OMP_NUM_THREADS": "1", "PYTHONPATH": "/root/src"})
    .add_local_dir("krypton", "/root/src/krypton")
    .add_local_dir("data/real", "/root/src/data/real")
    .add_local_file("models/krypton_two_level_gpu.pt", "/root/src/models/krypton_two_level_gpu.pt")
)
NPARTS = 100


@app.function(image=image, cpu=1.0, memory=1536, timeout=3600, max_containers=100)
def part(i: int) -> list[dict]:
    import os
    import warnings

    os.chdir("/root/src")
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from krypton.eval import two_level_bench as B
    from krypton.eval.sparse_bench import all_cases

    jobs = [(c, "sparse") for c in all_cases()] + [(c, "pk") for c in B.pk_cases()]
    go = B._engine("two_level", "models/krypton_two_level_gpu.pt")
    rows = []
    for j, (c, kind) in enumerate(jobs):
        if j % NPARTS != i:
            continue
        try:
            row = B.run_case(c, go, kind)
        except Exception as e:
            row = {"id": c["id"], "error": repr(e)}
        row["bench"] = kind
        for k in ("kind", "axis", "set"):
            if k in c:
                row[k] = c[k]
        rows.append(row)
    return rows


@app.local_entrypoint()
def main(out: str = "bench.jsonl", parts: str = ""):
    n = 0
    todo = [int(x) for x in parts.split(",")] if parts else list(range(NPARTS))
    with open(out, "a" if parts else "w") as f:
        for rows in part.map(todo, order_outputs=False):
            for r in rows:
                f.write(json.dumps(r) + "\n")
                n += 1
            f.flush()
            print("rows", n, flush=True)
