"""Train both learned pieces: the Level 1 keeper, then the Level 2 builder (which reads the keeper's runes).

CPU smoke run (here):   python -m krypton.train.train --n-keeper 3000 --n-builder 20000 --epochs 8
GPU run (Colab CLI):    see krypton/train/colab_train.py

Curves are drawn fresh from the grammar by seed; validation = a held-out seed range never used for training.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from krypton.stage1.model.builder import Builder
from krypton.stage1.model.keeper import Keeper
from krypton.train.data import builder_example, keeper_example

VAL_SEED0 = 10_000_000  # validation seeds start here; training seeds are 0..N


# ------------------------------------------------------------------------------------------- data generation
def _keeper_job(seed):
    try:
        return keeper_example(seed)
    except Exception:
        return None


_KEEPER = None


def _init_builder_worker(state):
    global _KEEPER
    torch.set_num_threads(1)
    if state is not None:
        _KEEPER = Keeper()
        _KEEPER.load_state_dict(state)
        _KEEPER.eval()


def _builder_job(seed):
    try:
        return builder_example(seed, _KEEPER)
    except Exception:
        return None


def gen(fn, seeds, workers, init=None, initargs=()):
    with Pool(workers, initializer=init, initargs=initargs) as p:
        return [r for r in p.imap(fn, seeds, chunksize=32) if r is not None]


# ------------------------------------------------------------------------------------------- keeper
def train_keeper(n, workers, device, log):
    t0 = time.time()
    tr = gen(_keeper_job, range(n), workers)
    va = gen(_keeper_job, range(VAL_SEED0, VAL_SEED0 + max(n // 10, 200)), workers)
    X = torch.as_tensor(np.concatenate([f for f, _ in tr]))
    Y = torch.as_tensor(np.concatenate([y for _, y in tr]))
    Xv = torch.as_tensor(np.concatenate([f for f, _ in va]))
    Yv = torch.as_tensor(np.concatenate([y for _, y in va]))
    log(f"keeper data: {len(X)} runs ({Y.mean():.1%} real) from {len(tr)} curves in {time.time() - t0:.0f}s")
    k = Keeper().to(device)
    opt = torch.optim.AdamW(k.parameters(), 3e-3, weight_decay=1e-4)
    # balanced: a missed real rune and a kept wiggle cost the same (real runs are the minority)
    lossf = nn.BCEWithLogitsLoss(pos_weight=((1 - Y.mean()) / Y.mean().clamp(min=1e-3)).detach())
    X, Y, Xv, Yv = X.to(device), Y.to(device), Xv.to(device), Yv.to(device)
    for ep in range(30):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 1024):
            b = perm[i:i + 1024]
            loss = lossf(k(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pv = torch.sigmoid(k(Xv)) >= 0.5
        acc = (pv == (Yv > 0.5)).float().mean().item()
        rec = (pv & (Yv > 0.5)).sum().item() / max((Yv > 0.5).sum().item(), 1)
        prec = (pv & (Yv > 0.5)).sum().item() / max(pv.sum().item(), 1)
    log(f"keeper val: accuracy {acc:.3f}, real runs found {rec:.3f}, kept runs that are real {prec:.3f}")
    return k.cpu(), {"acc": acc, "recall": rec, "precision": prec, "n_runs": len(X)}


# ------------------------------------------------------------------------------------------- builder
def collate(batch, device):
    B = len(batch)
    T = max(max(len(e["feats"]) for e in batch), 1)
    S = max(len(e["moves"]) for e in batch)
    F = batch[0]["feats"].shape[1] if len(batch[0]["feats"]) else 24
    feats = np.zeros((B, T, F), np.float32)
    out = {k: np.zeros((B, S), np.int64) for k in ("moves", "prev", "last", "next", "lo", "hi")}
    state = np.zeros((B, S, batch[0]["state"].shape[1]), np.float32)
    valid = np.zeros((B, S), bool)
    for i, e in enumerate(batch):
        n, s = len(e["feats"]), len(e["moves"])
        if n:
            feats[i, :n] = e["feats"]
        for k in out:
            out[k][i, :s] = e[k]
        out["prev"][i, :s] = np.where(e["prev"] < 0, 12, e["prev"])
        out["last"][i, :s] = np.where(e["last"] == -2, T + 1, e["last"])
        out["next"][i, :s] = np.where(e["next"] == -1, T, e["next"])
        state[i, :s] = e["state"]
        valid[i, :s] = True
    t = {k: torch.as_tensor(v, device=device) for k, v in out.items()}
    return torch.as_tensor(feats, device=device), t, torch.as_tensor(state, device=device), torch.as_tensor(valid, device=device)


def run_batch(model, batch, device):
    feats, t, state, valid = collate(batch, device)
    logits = model(feats, t["prev"], t["last"], t["next"], t["lo"], t["hi"], state)
    ce = nn.functional.cross_entropy(logits.transpose(1, 2), t["moves"], reduction="none")
    loss = (ce * valid).sum() / valid.sum()
    pred = logits.argmax(-1)
    right = (pred == t["moves"]) | ~valid
    move_acc = ((pred == t["moves"]) & valid).sum().item() / valid.sum().item()
    return loss, move_acc, right.all(1).float().mean().item()


def train_builder(keeper, n, epochs, workers, device, log, width=128, batch=64):
    t0 = time.time()
    state = keeper.state_dict() if keeper is not None else None
    tr = gen(_builder_job, range(n), workers, _init_builder_worker, (state,))
    va = gen(_builder_job, range(VAL_SEED0, VAL_SEED0 + max(n // 20, 300)), workers, _init_builder_worker, (state,))
    log(f"builder data: {len(tr)} train / {len(va)} val curves in {time.time() - t0:.0f}s "
        f"(mean {np.mean([len(e['feats']) for e in tr]):.1f} runes, {np.mean([len(e['moves']) for e in tr]):.1f} moves)")
    model = Builder(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * ((len(tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    hist = []
    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(ep).permutation(len(tr))
        tl = []
        for i in range(0, len(tr), batch):
            loss, _, _ = run_batch(model, [tr[j] for j in order[i:i + batch]], device)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(loss.item())
        model.eval()
        with torch.no_grad():
            vs = [run_batch(model, va[i:i + 256], device) for i in range(0, len(va), 256)]
        vl = float(np.mean([v[0].item() for v in vs]))
        vacc = float(np.mean([v[1] for v in vs]))
        vseq = float(np.mean([v[2] for v in vs]))
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(tl)), "val_loss": vl, "val_move_acc": vacc,
                     "val_all_moves_right": vseq})
        log(f"epoch {ep + 1}/{epochs}: train {np.mean(tl):.3f}  val {vl:.3f}  moves right {vacc:.3f}  "
            f"whole parse right {vseq:.3f}  ({time.time() - t0:.0f}s)")
    return model.cpu(), hist, len(tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-keeper", type=int, default=3000)
    ap.add_argument("--n-builder", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("models/krypton_two_level.pt"))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    logf = open(a.out.with_suffix(".log"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"device {a.device}, {a.workers} workers")
    keeper, kstats = train_keeper(a.n_keeper, a.workers, a.device, log)
    builder, hist, n_tr = train_builder(keeper, a.n_builder, a.epochs, a.workers, a.device, log, width=a.width)
    torch.save({"keeper": keeper.state_dict(), "builder": builder.state_dict(), "config": {"width": a.width}}, a.out)
    json.dump({"keeper": kstats, "builder": hist, "n_builder_curves": n_tr, "args": {k: str(v) for k, v in vars(a).items()}},
              open(a.out.with_suffix(".json"), "w"), indent=1)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
