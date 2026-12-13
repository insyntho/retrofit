"""Modal: synthetic examples on many CPUs, training on one A100.

    modal run argon/suggest/modal_app.py --n 400000 --epochs 12

Writes models/suggester.pt (state, library keys, width, validation metrics).
"""

from __future__ import annotations

import io
import pathlib

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy>=2.0", "scipy>=1.14", "sympy>=1.13", "torch>=2.4"
)
if modal.is_local():
    ROOT = pathlib.Path(__file__).resolve().parents[2]
    image = image.add_local_dir(ROOT / "argon", "/root/argon", ignore=["**/__pycache__"])
app = modal.App("argon-suggester")
vol = modal.Volume.from_name("argon-suggester-data", create_if_missing=True)
CHUNK = 4000


@app.function(image=image, cpu=1, timeout=1200, volumes={"/data": vol}, max_containers=100)
def gen(seed: int) -> str:
    import numpy as np

    from argon.suggest.data import shard

    X, S, L = shard(seed, CHUNK)
    path = f"/data/shard_{seed:05d}.npz"
    np.savez(path, X=X, S=S, L=L)
    vol.commit()
    return path


@app.function(image=image, gpu="A100", cpu=8, memory=32768, timeout=3600, volumes={"/data": vol})
def fit(paths: list[str], epochs: int) -> tuple[bytes, list[str]]:
    import numpy as np
    import torch

    from argon.grammar.library import library
    from argon.suggest.train import train

    vol.reload()
    parts = [np.load(p) for p in paths]
    X, S, L = (np.concatenate([p[k] for p in parts]) for k in ("X", "S", "L"))
    nv = 20000
    logs: list[str] = []

    def log(m):
        print(m, flush=True)
        logs.append(m)

    net, metrics = train(X[nv:], S[nv:], L[nv:], X[:nv], S[:nv], L[:nv], epochs=epochs, log=log)
    buf = io.BytesIO()
    torch.save(
        {
            "state": net.state_dict(),
            "keys": [p.key for p in library()],
            "width": 128,
            "metrics": metrics,
            "n_train": int(len(L) - nv),
        },
        buf,
    )
    return buf.getvalue(), logs


@app.local_entrypoint()
def main(n: int = 400000, epochs: int = 12, out: str = "models/suggester.pt"):
    seeds = list(range(1, n // CHUNK + 1))
    paths = sorted(gen.map(seeds, order_outputs=False))
    print(f"generated {len(paths) * CHUNK} examples")
    blob, logs = fit.remote(paths, epochs)
    p = ROOT / out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(blob)
    print("\n".join(logs[-3:]), "->", p)
