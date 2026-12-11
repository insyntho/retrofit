"""Modal: generate grammar curves on many CPUs, train the reader on one A100.

modal run src/model/reader/modal_app.py --n 400000 --epochs 14
"""

from __future__ import annotations

import io
import pathlib

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "scipy", "torch")
if modal.is_local():
    ROOT = pathlib.Path(__file__).resolve().parents[3]
    image = image.add_local_dir(
        ROOT / "lib", "/root/retrofit/lib", ignore=["__init__.py", "**/__pycache__"]
    ).add_local_dir(
        ROOT / "src" / "model" / "reader",
        "/root/retrofit/src/model/reader",
        ignore=["**/__pycache__"],
    )
app = modal.App("retrofit-neon-reader")
vol = modal.Volume.from_name("retrofit-neon-data", create_if_missing=True)
CHUNK = 2000


def _path():
    import sys

    for p in ("/root/retrofit",):
        sys.path.insert(0, p)
    for pkg in ("/root/retrofit/lib", "/root/retrofit/src", "/root/retrofit/src/model"):
        pathlib.Path(pkg, "__init__.py").touch()


@app.function(image=image, cpu=2, timeout=900, volumes={"/data": vol}, max_containers=100)
def gen(seed: int) -> str:
    _path()
    import numpy as np

    from src.model.reader.synth import make_batch

    out = {k: [] for k in ("X", "y", "L", "S")}
    for j in range(CHUNK // 250):
        b = make_batch(seed * 1000 + j, 250)
        for k in out:
            out[k].append(b[k])
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["X"] = out["X"].astype(np.float16)
    path = f"/data/shard_{seed:05d}.npz"
    np.savez(path, **out)
    vol.commit()
    return path


@app.function(image=image, gpu="A100", cpu=8, memory=32768, timeout=1800, volumes={"/data": vol})
def fit(paths: list[str], epochs: int) -> tuple[bytes, list[str]]:
    _path()
    import numpy as np
    import torch

    from src.model.reader.train import train

    vol.reload()
    parts = [np.load(p) for p in paths]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "y", "L", "S")}
    data["X"] = data["X"].astype(np.float32)
    nv = 8000
    val = {k: v[:nv] for k, v in data.items()}
    tr = {k: v[nv:] for k, v in data.items()}
    logs = []

    def log(m):
        print(m, flush=True)
        logs.append(m)

    model, metrics = train(tr, val, epochs=epochs, log=log)
    buf = io.BytesIO()
    torch.save({"state": model.state_dict(), "metrics": metrics, "n_train": len(tr["y"])}, buf)
    return buf.getvalue(), logs


@app.local_entrypoint()
def main(n: int = 400000, epochs: int = 14, out: str = "models/reader_neon.pt"):
    seeds = list(range(1, n // CHUNK + 1))
    paths = list(gen.map(seeds, order_outputs=False))
    print(f"generated {len(paths) * CHUNK} curves")
    ckpt, logs = fit.remote(sorted(paths), epochs)
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(ckpt)
    print("\n".join(logs[-3:]), "->", p)
