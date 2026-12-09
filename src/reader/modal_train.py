"""Rune reader on Modal: fan out curve generation on CPU containers, train on one GPU.

Generation is the expensive part (string + ride per curve, ~25 curves/s/core), so it runs as
many small CPU containers writing shards into a Modal Volume. Training reads the shards on a
single L4 and evaluates on: held-out synthetic val, and the curves people labelled in the app
(rune heads vs truth, "interesting" head vs the human marks, rule as baseline).

Cost (Modal list prices, Dec 2026: CPU $0.0000131/core/s, L4 ~$0.0002/s):
  500k curves ~ 20k core-s ~ $0.35 (+ memory ~$0.05); training 30 epochs on L4 ~ 10-15 min ~ $0.2.

Usage:
  modal run src/reader/modal_train.py::generate --n 500000 --tag r500k
  modal run src/reader/modal_train.py::fit --tag r500k --epochs 30 --width 128 --out reader.pt
"""

from __future__ import annotations

import glob
import io
import json
import os
import time

import modal

_THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.0", "scipy>=1.14", "matplotlib>=3.9", "torch>=2.4")
    .env(_THREADS)
    .add_local_python_source("src", "lib", "eval")
)
VOL = modal.Volume.from_name("retrofit-reader-data", create_if_missing=True)
app = modal.App("retrofit-rune-reader")
SHARD = 10_000


@app.function(image=IMAGE, cpu=4.0, memory=4096, timeout=1800, volumes={"/data": VOL}, max_containers=20)
def gen_shard(tag: str, i: int, n: int, seed: int, boxes: bool = False) -> str:
    from src.reader.data import generate

    t0 = time.time()
    d = generate(n, seed, workers=4, with_boxes=boxes)
    path = f"/data/{tag}/shard_{i:04d}.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d.save(path)
    VOL.commit()
    return f"{path}: {len(d)} in {time.time() - t0:.0f}s"


@app.local_entrypoint()
def generate(n: int = 500_000, n_val: int = 20_000, tag: str = "r500k", seed: int = 1, boxes: bool = False) -> None:
    jobs = [(f"{tag}/train", i, min(SHARD, n - i * SHARD), seed * 100_003 + i, boxes) for i in range((n + SHARD - 1) // SHARD)]
    jobs += [(f"{tag}/val", i, min(SHARD, n_val - i * SHARD), seed * 100_003 + 77_777 + i, boxes)
             for i in range((n_val + SHARD - 1) // SHARD)]
    t0 = time.time()
    for msg in gen_shard.starmap(jobs):
        print(msg, flush=True)
    print(f"done: {len(jobs)} shards in {time.time() - t0:.0f}s")


def _load_dir(path: str):  # noqa: ANN202
    import numpy as np

    from src.reader.data import ReaderData

    parts = [ReaderData.load(f) for f in sorted(glob.glob(f"{path}/shard_*.npz"))]
    return ReaderData(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in parts[0].__dict__
                         if getattr(parts[0], k) is not None})


@app.function(image=IMAGE, gpu="L4", cpu=4.0, memory=24576, timeout=3600, volumes={"/data": VOL})
def train_remote(tag: str, epochs: int, width: int, bs: int, lr: float, labels: dict[str, str]) -> dict:
    import tempfile

    import torch

    from src.reader import train as T

    torch.set_num_threads(4)
    dtr, dva = _load_dir(f"/data/{tag}/train"), _load_dir(f"/data/{tag}/val")
    print(f"train {len(dtr)}  val {len(dva)}", flush=True)
    t0 = time.time()
    m = T.train(dtr, epochs, bs=bs, lr=lr, device="cuda", width=width)
    res = {"train_s": round(time.time() - t0), "n_train": len(dtr), "epochs": epochs, "width": width,
           "synthetic val": T.evaluate(m, dva)}
    with tempfile.TemporaryDirectory() as td:
        for name, body in labels.items():
            open(os.path.join(td, name), "w").write(body)
        rows = T.load_human(os.path.join(td, "*.json"))
    res["app curves"] = T.app_rune_eval(m, rows)
    res["interesting vs humans"] = T.human_eval(m, rows)
    res["n_human"] = len(rows)
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    res["_state"] = buf.getvalue()
    return res


@app.local_entrypoint()
def fit(tag: str = "r500k", epochs: int = 30, width: int = 128, bs: int = 1024, lr: float = 3e-3,
        labels: str = "/mnt/project-files/human-battery/labels/*/hb_*.json", out: str = "reader.pt") -> None:
    lab = {f"{i:04d}_{os.path.basename(f)}": open(f).read() for i, f in enumerate(sorted(glob.glob(labels)))}
    res = train_remote.remote(tag, epochs, width, bs, lr, lab)
    open(out, "wb").write(res.pop("_state"))
    print(json.dumps(res, indent=1))
    open(out.replace(".pt", ".json"), "w").write(json.dumps(res, indent=1))
