"""Training loop (runs anywhere; Modal only supplies the GPU and the data).

Metric that matters for the compressor: within the true piece's cost, how far down the
suggester's order the true piece sits (`tier_recall@K` = it is among the first K tried).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from ..grammar.library import library
from .model import Suggester


def tier_ranks(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Position (0 = first) of each true piece among the pieces of its own cost."""
    cost = np.array([p.cost for p in library()])
    out = np.empty(len(labels), int)
    for i, (z, y) in enumerate(zip(logits, labels, strict=True)):
        same = cost == cost[y]
        out[i] = int(np.sum(z[same] > z[y]))
    return out


def evaluate(net: Suggester, X, S, L, device, batch: int = 4096) -> dict:
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(L), batch):
            x = torch.from_numpy(X[i : i + batch]).float().to(device)
            s = torch.from_numpy(S[i : i + batch]).float().to(device)
            outs.append(net(x, s).float().cpu().numpy())
    z = np.concatenate(outs)
    top = np.argsort(-z, 1)
    r = tier_ranks(z, L)
    return {
        "top1": float(np.mean(top[:, 0] == L)),
        "top10": float(np.mean(np.any(top[:, :10] == L[:, None], 1))),
        "tier_recall@5": float(np.mean(r < 5)),
        "tier_recall@10": float(np.mean(r < 10)),
        "tier_recall@20": float(np.mean(r < 20)),
        "tier_median_rank": float(np.median(r)),
    }


def train(X, S, L, Xv, Sv, Lv, epochs: int = 12, batch: int = 1024, width: int = 128, log=print):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Suggester(len(library()), width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(L) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=max(steps, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt = torch.from_numpy(X)
    St = torch.from_numpy(S).float()
    Lt = torch.from_numpy(L.astype(np.int64))
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(L))
        t0, total = time.time(), 0.0
        for k in range(len(L) // batch):
            idx = perm[k * batch : (k + 1) * batch]
            x = Xt[idx].float().to(device, non_blocking=True)
            s, y = St[idx].to(device), Lt[idx].to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = loss_fn(net(x, s), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        m = evaluate(net, Xv, Sv, Lv, device)
        log(
            f"epoch {ep + 1}/{epochs} loss {total / max(len(L) // batch, 1):.3f} "
            f"{time.time() - t0:.0f}s " + " ".join(f"{k} {v:.3f}" for k, v in m.items())
        )
    return net.cpu().eval(), m
