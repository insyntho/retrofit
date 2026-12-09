"""Which boxes help identify runes? Ablation on Modal.

Edy, 12-09: "The humans drew bigger/smaller regions, sure. And the code makes its regions based
on the data. But *which one* does better for identifying runes, I wonder?"

Metric = rune accuracy (y, x, m, osc, all four), not agreement with anyone's labels.

Two probes, same data (100k train / 20k val rune-gen curves, string only):
  A. boxes ONLY: the reader sees nothing but the blue/red strip on the time axis (128 cells).
     How much of the rune survives in the boxes = how informative that box rule is.
     Variants: mid90 / kavg rule x lens aspect {1:1, 2:1, 3:1, Talbot}; human-tuned interesting
     head; no boxes (chance floor).
  B. full ride channels + the box strip as an extra channel: does any box rule ADD anything on
     top of what the reader already reads from the string?

Usage:
  modal run src/reader/modal_train.py::generate --n 100000 --n-val 20000 --tag box120k --boxes
  modal run src/reader/ablation.py --tag box120k --ckpt /mnt/project-files/models/rune_reader_r500k.pt
"""

from __future__ import annotations

import glob
import json
import os
import tempfile
import time

import modal

from src.reader.modal_train import IMAGE, VOL, _load_dir

app = modal.App("retrofit-box-ablation")


def _human_masks(ckpt: bytes, rows, datasets, width: int = 128):  # noqa: ANN001, ANN202
    """Fine-tune the r500k interesting head on all human curves, read it on every sample.

    Returns per-dataset (B, N_BOX) masks on the uniform-time grid, plus out-of-fold masks for
    the human curves themselves (so the app-curve eval never sees its own labels)."""
    import io

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.reader.boxes import N_BOX
    from src.reader.model import RuneReader

    def finetune(idx):  # noqa: ANN001, ANN202
        m = RuneReader(width=width)
        m.load_state_dict(torch.load(io.BytesIO(ckpt), map_location="cpu"))
        opt = torch.optim.Adam(m.seg.parameters(), lr=1e-3)
        ch = torch.from_numpy(np.stack([rows[i][0] for i in idx]))
        cx = torch.from_numpy(np.stack([rows[i][1] for i in idx]))
        hy = torch.from_numpy(np.stack([rows[i][3] for i in idx]))
        m.eval()
        for _ in range(60):
            loss = F.binary_cross_entropy_with_logits(m(ch, cx)["seg"], hy)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return m

    tq_box = np.linspace(0.0, 1.0, N_BOX)

    @torch.no_grad()
    def read(m, ch, cx, tg):  # noqa: ANN001, ANN202
        out = []
        for i in range(0, len(ch), 8192):
            seg = (m(torch.from_numpy(ch[i : i + 8192]), torch.from_numpy(cx[i : i + 8192]))["seg"] > 0).numpy()
            for sg, t in zip(seg, tg[i : i + 8192], strict=True):
                j = np.clip(np.searchsorted(t, tq_box, side="right") - 1, 0, len(t) - 1)
                out.append(sg[j])
        return np.asarray(out, np.float32)

    full = finetune(np.arange(len(rows)))
    res = [read(full, d.channels, d.context, d.tgrid) for d in datasets]
    oof = np.zeros((len(rows), N_BOX), np.float32)
    idx = np.arange(len(rows))
    for k in range(5):
        te = idx[k::5]
        mk = finetune(np.setdiff1d(idx, te))
        oof[te] = read(mk, np.stack([rows[i][0] for i in te]), np.stack([rows[i][1] for i in te]),
                       np.stack([rows[i][4] for i in te]))
    return res, oof


def _fit_eval(Xtr, Ctr, ytr, Xva, Cva, yva, Xapp, Capp, yapp, epochs, width, device):  # noqa: ANN001, ANN202, N803
    """Train rune heads only (no seg target) and report accuracies."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.reader.model import RuneReader

    torch.manual_seed(0)
    m = RuneReader(n_ch=Xtr.shape[1], width=width)
    m.set_norm(Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6,
               Ctr.mean(0, keepdims=True), Ctr.std(0, keepdims=True) + 1e-6)
    m.to(device)
    X, C = torch.from_numpy(Xtr).to(device), torch.from_numpy(Ctr).to(device)
    Y = {k: torch.from_numpy(v).to(device) for k, v in ytr.items()}
    bs, n = 1024, len(Xtr)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((n + bs - 1) // bs))

    def ce(lg, t):  # noqa: ANN001, ANN202
        ok = t >= 0
        return F.cross_entropy(lg[ok], t[ok]) if ok.any() else lg.sum() * 0

    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            ib = perm[i : i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                o = m(X[ib], C[ib])
            o = {k: v.float() for k, v in o.items()}
            ok = Y["osc"][ib] >= 0
            loss = (ce(o["y"], Y["y"][ib]) + ce(o["x"], Y["x"][ib]) + ce(o["m"], Y["m"][ib])
                    + (F.binary_cross_entropy_with_logits(o["osc"][ok], Y["osc"][ib][ok].float()) if ok.any() else 0)
                    + F.binary_cross_entropy_with_logits(o["mixed"], Y["mixed"][ib]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    m.eval().cpu()

    @torch.no_grad()
    def acc(Xe, Ce, ye):  # noqa: ANN001, ANN202, N803
        outs = [m(torch.from_numpy(Xe[i : i + 8192]), torch.from_numpy(Ce[i : i + 8192])) for i in range(0, len(Xe), 8192)]
        o = {k: torch.cat([q[k] for q in outs]).numpy() for k in outs[0]}
        r = ye["mixed"] < 0.5
        p = {"y": o["y"].argmax(-1), "x": o["x"].argmax(-1), "m": o["m"].argmax(-1), "osc": (o["osc"] > 0).astype(int)}
        res = {k: round(float(np.mean(p[k][r] == ye[k][r])), 4) for k in p}
        res["all4"] = round(float(np.mean(np.all([p[k][r] == ye[k][r] for k in p], 0))), 4)
        return res

    out = {"val": acc(Xva, Cva, yva)}
    if Xapp is not None:
        out["app"] = acc(Xapp, Capp, yapp)
    return out


@app.function(image=IMAGE, gpu="L4", cpu=4.0, memory=24576, timeout=3600, volumes={"/data": VOL})
def ablate_remote(tag: str, ckpt: bytes, labels: dict[str, str], epochs: int, width_full: int) -> dict:
    import numpy as np
    import torch

    from src.reader import train as T
    from src.reader.boxes import N_BOX, VARIANTS, all_masks, string_on_time

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    dtr, dva = _load_dir(f"/data/{tag}/train"), _load_dir(f"/data/{tag}/val")
    print(f"train {len(dtr)} val {len(dva)}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        for name, body in labels.items():
            open(os.path.join(td, name), "w").write(body)
        rows = T.load_human(os.path.join(td, "*.json"), keep_curve=True)
    (htr, hva), hoof = _human_masks(ckpt, rows, (dtr, dva))
    print(f"human masks done ({time.time() - t0:.0f}s); blue frac train {htr.mean():.2f}", flush=True)

    # App curves (runes only) with their rule masks from the string.
    app_i = [i for i, r in enumerate(rows) if r[5] is not None]
    app_boxes = np.stack([all_masks(string_on_time(rows[i][6].time, rows[i][6].height)) for i in app_i]).astype(np.float32)
    app_lab = np.array([rows[i][5] for i in app_i])
    yapp = {"y": app_lab[:, 0], "x": app_lab[:, 1], "m": app_lab[:, 2], "osc": app_lab[:, 3], "mixed": np.zeros(len(app_i), np.float32)}
    app_ch = np.stack([rows[i][0] for i in app_i])
    app_cx = np.stack([rows[i][1] for i in app_i])
    app_tg = np.stack([rows[i][4] for i in app_i])
    app_h = hoof[app_i]

    def lab(d):  # noqa: ANN001, ANN202
        return {"y": d.y, "x": d.x, "m": d.m, "osc": d.osc, "mixed": d.mixed}

    masks = {v: (dtr.boxes[:, j].astype(np.float32), dva.boxes[:, j].astype(np.float32), app_boxes[:, j])
             for j, v in enumerate(VARIANTS)}
    masks["human-tuned head"] = (htr, hva, app_h)
    res: dict = {"blue_frac": {k: round(float(v[1].mean()), 3) for k, v in masks.items()}}

    # A. boxes only (no context, no channels): what does the strip alone say about the rune?
    z = lambda n: np.zeros((n, 12), np.float32)  # noqa: E731
    res["A boxes only"] = {}
    for name, (mtr, mva, mapp) in [*masks.items(), ("no boxes", tuple(np.zeros_like(x) for x in masks["mid90@2.0"]))]:
        r = _fit_eval(mtr[:, None], z(len(mtr)), lab(dtr), mva[:, None], z(len(mva)), lab(dva),
                      mapp[:, None], z(len(mapp)), yapp, epochs, 64, "cuda")
        res["A boxes only"][name] = r
        print(f"A {name:18s} {r}  ({time.time() - t0:.0f}s)", flush=True)

    # B. full channels + box strip resampled onto the arc-length grid.
    def on_arc(mk, tg):  # noqa: ANN001, ANN202
        j = np.clip((tg * (N_BOX - 1)).round().astype(int), 0, N_BOX - 1)
        return np.take_along_axis(mk, j, 1)[:, None].astype(np.float32)

    res["B full + boxes"] = {}
    for name in ("no boxes", "mid90@talbot", "kavg@2.0", "human-tuned head"):
        if name == "no boxes":
            Xtr, Xva, Xapp = dtr.channels, dva.channels, app_ch
        else:
            mtr, mva, mapp = masks[name]
            Xtr = np.concatenate([dtr.channels, on_arc(mtr, dtr.tgrid)], 1)
            Xva = np.concatenate([dva.channels, on_arc(mva, dva.tgrid)], 1)
            Xapp = np.concatenate([app_ch, on_arc(mapp, app_tg)], 1)
        r = _fit_eval(Xtr, dtr.context, lab(dtr), Xva, dva.context, lab(dva), Xapp, app_cx, yapp,
                      epochs, width_full, "cuda")
        res["B full + boxes"][name] = r
        print(f"B {name:18s} {r}  ({time.time() - t0:.0f}s)", flush=True)
    res["seconds"] = round(time.time() - t0)
    return res


@app.local_entrypoint()
def main(tag: str = "box120k", ckpt: str = "/mnt/project-files/models/rune_reader_r500k.pt", epochs: int = 15,
         width_full: int = 128, labels: str = "/mnt/project-files/human-battery/labels/*/hb_*.json",
         out: str = "ablation.json") -> None:
    lab = {f"{i:04d}_{os.path.basename(f)}": open(f).read() for i, f in enumerate(sorted(glob.glob(labels)))}
    res = ablate_remote.remote(tag, open(ckpt, "rb").read(), lab, epochs, width_full)
    print(json.dumps(res, indent=1))
    open(out, "w").write(json.dumps(res, indent=1))
