"""Train + evaluate the rune reader (CPU is enough: ~60k curves x 64 points).

Eval:
  * per-head accuracy on held-out rune-gen curves (y, x, m, osc), joint accuracy of all four,
    mixed-vs-rune accuracy;
  * "interesting" head vs human labels (Ioan's 50 curves): time-weighted agreement, next to the
    hand rule (bend_boxes) on the same curves. Human labels are also used as extra supervision
    for the interesting head in a 5-fold fine-tune, reported fold-out only.
"""

from __future__ import annotations

import argparse
import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from lib import build_curve, build_trace
from src.reader.data import X_AXES, Y_AXES, ReaderData, features_from_curve
from src.reader.model import RuneReader


def _masked_ce(logits, target):  # noqa: ANN001, ANN202
    ok = target >= 0
    return F.cross_entropy(logits[ok], target[ok]) if ok.any() else logits.sum() * 0


def loss_fn(out, b, seg_w: float = 0.5):  # noqa: ANN001, ANN201
    ok = b["osc"] >= 0
    l_osc = F.binary_cross_entropy_with_logits(out["osc"][ok], b["osc"][ok].float()) if ok.any() else out["osc"].sum() * 0
    return (
        _masked_ce(out["y"], b["y"]) + _masked_ce(out["x"], b["x"]) + _masked_ce(out["m"], b["m"]) + l_osc
        + F.binary_cross_entropy_with_logits(out["mixed"], b["mixed"])
        + seg_w * F.binary_cross_entropy_with_logits(out["seg"], b["bends"])
    )


def _tensors(d: ReaderData, idx=None):  # noqa: ANN001, ANN202
    sl = slice(None) if idx is None else idx
    return {k: torch.from_numpy(getattr(d, k)[sl]) for k in ("channels", "context", "y", "x", "m", "osc", "mixed", "bends")}


def train(d: ReaderData, epochs: int, bs: int = 256, lr: float = 2e-3, seed: int = 0,
          device: str = "cpu", width: int = 64) -> RuneReader:
    torch.manual_seed(seed)
    model = RuneReader(width=width)
    model.set_norm(d.channels.mean((0, 2), keepdims=True), d.channels.std((0, 2), keepdims=True) + 1e-6,
                   d.context.mean(0, keepdims=True), d.context.std(0, keepdims=True) + 1e-6)
    model.to(device)
    cuda = device.startswith("cuda")
    if cuda:  # fp32 weights, TF32 matmuls, bf16 autocast: never f64 on a GPU (L4 f64 is ~1/64 speed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    T = {k: v.to(device) for k, v in _tensors(d).items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(d) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(d), device=device)
        tot = 0.0
        t0 = time.time()
        for i in range(0, len(d), bs):
            ib = perm[i : i + bs]
            b = {k: v[ib] for k, v in T.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                out = model(b["channels"], b["context"])
            loss = loss_fn({k: v.float() for k, v in out.items()}, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(ib)
        print(f"epoch {ep + 1}/{epochs} loss {tot / len(d):.3f} ({time.time() - t0:.0f}s)", flush=True)
    return model.cpu()


@torch.no_grad()
def evaluate(model: RuneReader, d: ReaderData) -> dict[str, float]:
    model.eval()
    T = _tensors(d)
    outs = [model(T["channels"][i : i + 4096], T["context"][i : i + 4096]) for i in range(0, len(d), 4096)]
    out = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    r = T["mixed"] < 0.5
    acc = {}
    for k in ("y", "x", "m"):
        acc[k] = float((out[k].argmax(-1)[r] == T[k][r]).float().mean())
    acc["osc"] = float(((out["osc"][r] > 0).long() == T["osc"][r]).float().mean())
    joint = (out["y"].argmax(-1) == T["y"]) & (out["x"].argmax(-1) == T["x"]) & (out["m"].argmax(-1) == T["m"]) & ((out["osc"] > 0).long() == T["osc"])
    acc["joint (all 4 right)"] = float(joint[r].float().mean())
    acc["mixed vs rune"] = float(((out["mixed"] > 0).float() == T["mixed"]).float().mean())
    acc["interesting vs bend rule"] = float(((out["seg"] > 0).float() == T["bends"]).float().mean())
    # confusion for y
    cm = np.zeros((3, 3), int)
    for t_, p_ in zip(T["y"][r].numpy(), out["y"].argmax(-1)[r].numpy(), strict=True):
        cm[t_, p_] += 1
    acc["_y_confusion"] = cm.tolist()
    # m by object: which runes can't tell one component from two (identifiability, not effort)
    pm = out["m"].argmax(-1)
    by = {}
    for yy in range(3):
        for xx in range(2):
            for oo in range(2):
                sel = r & (T["y"] == yy) & (T["x"] == xx) & (T["osc"] == oo)
                if sel.any():
                    key = f"{Y_AXES[yy]}-{X_AXES[xx]}{'-osc' if oo else ''}"
                    by[key] = round(float((pm[sel] == T["m"][sel]).float().mean()), 3)
    acc["_m_acc_by_object"] = by
    return acc


def load_human(pattern: str, keep_curve: bool = False):  # noqa: ANN201
    rows = []
    for f in sorted(glob.glob(pattern)):
        j = json.load(open(f))
        dots = np.asarray(j["dots"], float)
        curve = build_curve(build_trace(dots[:, 0], dots[:, 1], output_name="y"))
        ch, ctx, rule, tq = features_from_curve(curve)
        hum = np.zeros_like(rule)
        for s in j["marks"]["segments"]:
            if s["color"] == "blue":
                hum[(tq >= s["t0"]) & (tq <= s["t1"])] = 1.0
        tr = j.get("truth", {}).get("rune")
        lab = (Y_AXES.index(tr["y"]), X_AXES.index(tr["x"]), int(tr["m"]) - 1, int(bool(tr["osc"]))) if tr else None
        rows.append((ch, ctx, rule, hum, tq, lab) + ((curve,) if keep_curve else ()))
    return rows


@torch.no_grad()
def app_rune_eval(model: RuneReader, rows) -> dict[str, float]:  # noqa: ANN001
    """Rune heads on the curves people labelled in the app (generated in-browser, unseen)."""
    rr = [r for r in rows if r[5] is not None]
    if not rr:
        return {}
    model.eval()
    out = model(torch.from_numpy(np.stack([r[0] for r in rr])), torch.from_numpy(np.stack([r[1] for r in rr])))
    lab = np.array([r[5] for r in rr])
    p = np.stack([out["y"].argmax(-1).numpy(), out["x"].argmax(-1).numpy(), out["m"].argmax(-1).numpy(),
                  (out["osc"] > 0).long().numpy()], 1)
    res = {f"app {k}": float(np.mean(p[:, i] == lab[:, i])) for i, k in enumerate(("y", "x", "m", "osc"))}
    res["app joint"] = float(np.mean(np.all(p == lab, 1)))
    res["app n"] = len(rr)
    return res


def _agree(a, b, tq):  # noqa: ANN001, ANN202
    w = np.gradient(tq)  # weight by time so it matches "share of the timeline"
    return float(np.sum(w * (a == b)) / np.sum(w))


@torch.no_grad()
def _seg(model, rows):  # noqa: ANN001, ANN202
    model.eval()
    ch = torch.from_numpy(np.stack([r[0] for r in rows]))
    cx = torch.from_numpy(np.stack([r[1] for r in rows]))
    return (model(ch, cx)["seg"] > 0).float().numpy()


def human_eval(model: RuneReader, rows, folds: int = 5, ft_epochs: int = 60) -> dict[str, float]:
    base = _seg(model, rows)
    res = {
        "rule vs human": float(np.mean([_agree(r[2], r[3], r[4]) for r in rows])),
        "model (synthetic only) vs human": float(np.mean([_agree(p, r[3], r[4]) for p, r in zip(base, rows, strict=True)])),
    }
    # 5-fold: fine-tune only the seg head on the other folds' human labels.
    idx = np.arange(len(rows))
    scores = []
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        model.load_state_dict(sd)
        opt = torch.optim.Adam(model.seg.parameters(), lr=1e-3)
        ch = torch.from_numpy(np.stack([rows[i][0] for i in tr]))
        cx = torch.from_numpy(np.stack([rows[i][1] for i in tr]))
        hy = torch.from_numpy(np.stack([rows[i][3] for i in tr]))
        model.eval()  # keep BN stats; only the seg head moves
        for _ in range(ft_epochs):
            loss = F.binary_cross_entropy_with_logits(model(ch, cx)["seg"], hy)
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred = _seg(model, [rows[i] for i in te])
        scores += [_agree(p, rows[i][3], rows[i][4]) for p, i in zip(pred, te, strict=True)]
    model.load_state_dict(sd)
    res["model + human fine-tune (held-out folds) vs human"] = float(np.mean(scores))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--human", default="/mnt/project-files/human-battery/labels/*/hb_*.json")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    dtr, dva = ReaderData.load(a.train), ReaderData.load(a.val)
    m = train(dtr, a.epochs)
    print(json.dumps(evaluate(m, dva), indent=1))
    rows = load_human(a.human)
    print(f"human-labelled curves: {len(rows)}")
    print(json.dumps(human_eval(m, rows), indent=1))
    if a.save:
        torch.save(m.state_dict(), a.save)
