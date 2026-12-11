"""Train the Stage I reader on synthetic grammar curves."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from src.model.reader.net import Reader


def train(
    data: dict,
    val: dict,
    epochs: int = 12,
    batch: int = 512,
    lr: float = 2e-3,
    device: str = "cuda",
    log=print,
    budget_s: float = 1200.0,
) -> tuple[Reader, dict]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    X, y, L, S = (torch.as_tensor(data[k]).to(device) for k in ("X", "y", "L", "S"))
    X, y, L = X.float(), y.long(), L.long()
    model = Reader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(X) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0, step = time.time(), 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(len(X) // batch):
            idx = perm[i * batch : (i + 1) * batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                lt, ll = model(X[idx], S[idx])
                loss = F.cross_entropy(lt.float(), y[idx], label_smoothing=0.05) + F.cross_entropy(
                    ll.float(), L[idx]
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < steps - 1:
                sched.step()
            step += 1
        metrics = evaluate(model, val, device)
        log(f"epoch {ep} loss {loss.item():.3f} {metrics} {time.time() - t0:.0f}s")
        if time.time() - t0 > budget_s:
            break
    return model, metrics


@torch.no_grad()
def evaluate(model, val, device):
    model.eval()
    X = torch.as_tensor(val["X"]).float().to(device)
    S = torch.as_tensor(val["S"]).to(device)
    preds, lets = [], []
    for i in range(0, len(X), 2048):
        lt, ll = model(X[i : i + 2048], S[i : i + 2048])
        preds.append(lt.float().softmax(-1).cpu())
        lets.append(ll.argmax(1).cpu())
    P = torch.cat(preds).numpy()
    Lp = torch.cat(lets).numpy()
    y = np.asarray(val["y"])
    top3 = np.argsort(-P, 1)[:, :3]
    return dict(
        top1=round(float((top3[:, 0] == y).mean()), 4),
        top3=round(float((top3 == y[:, None]).any(1).mean()), 4),
        letter=round(float((Lp == np.asarray(val["L"])).mean()), 4),
    )
