"""Modal fan-out for sparse_run (CPU only, frugal). modal run krypton/eval/modal_sparse.py --cases X --out Y --ckpt Z"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/r")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy>=2.0", "scipy>=1.14", "matplotlib")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
         .add_local_dir(ROOT / "krypton", "/root/r/krypton")
         .add_local_dir(ROOT / "src", "/root/r/src")
         .add_local_dir(ROOT / "lib", "/root/r/lib")
         .add_local_file(ROOT / "models" / "reader_neon.pt", "/root/r/models/reader_neon.pt")
         .add_local_file("/tmp/kv4/krypton_v4_final.pt", "/root/ckpt.pt"))
app = modal.App("retrofit-sparse-bench", image=image)


@app.function(cpu=1, timeout=1800, max_containers=80)
def chunk(cases, neon, dense_refit, stage2):
    import sys
    sys.path.insert(0, "/root/r")
    import os
    os.chdir("/root/r")
    import torch
    from krypton.eval.sparse_run import load_model, run_case
    torch.set_num_threads(1)
    m = load_model("/root/ckpt.pt")
    return [run_case(c, m, "/root/r" if neon else None, dense_refit, stage2) for c in cases]


@app.local_entrypoint()
def main(cases: str, out: str, nchunks: int = 60, neon: bool = True, dense_refit: bool = False, stage2: str = "v4"):
    cs = json.load(open(cases))
    parts = [cs[i::nchunks] for i in range(nchunks)]
    with open(out, "w") as f:
        for res in chunk.map(parts, kwargs={"neon": neon, "dense_refit": dense_refit, "stage2": stage2}):
            for r in res:
                f.write(json.dumps(r) + "\n")
