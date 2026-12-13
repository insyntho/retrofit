"""Modal: generate 250k live Krypton grammar curves on 100 CPUs, train on 1 A100.

Run:
  .venv/bin/modal run krypton/train/modal_app.py --n 250000 --epochs 16
"""

from __future__ import annotations

import io
import pathlib

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "scipy", "torch")
if modal.is_local():
    ROOT = pathlib.Path(__file__).resolve().parents[2]
    image = image.add_local_dir(
        ROOT / "krypton",
        "/root/retrofit/krypton",
        ignore=["**/__pycache__"],
    )

app = modal.App("retrofit-krypton-v4")
vol = modal.Volume.from_name("retrofit-krypton-v4-data", create_if_missing=True)
CHUNK = 2000
MAX_ACT_LEN = 32


def _setup_path() -> None:
    import sys

    if "/root/retrofit" not in sys.path:
        sys.path.insert(0, "/root/retrofit")


@app.function(image=image, cpu=2, timeout=900, volumes={"/data": vol}, max_containers=100)
def gen_shard(seed: int, n_samples: int = CHUNK) -> str:
    _setup_path()
    import numpy as np

    from krypton.grammar.sampler import sample_curve
    from krypton.sense import charged_rune_labels, dots_to_tensor

    path = f"/data/krypton_v4_shard_{seed:05d}.npz"
    if pathlib.Path(path).exists():
        return path

    rng = np.random.default_rng(seed * 10007 + 17)
    X = np.empty((n_samples, 256, 5), dtype=np.float16)
    R = np.empty((n_samples, 256), dtype=np.uint8)
    A = np.full((n_samples, MAX_ACT_LEN), -1, dtype=np.int8)
    A_len = np.empty((n_samples,), dtype=np.uint8)

    for i in range(n_samples):
        c = sample_curve(rng, archetype_prob=0.50, max_depth=6, n_dense=256)
        x_np, _, tr = dots_to_tensor(c.t_dots, c.y_dots, n=256)
        r_np = charged_rune_labels(tr)
        acts = c.actions[:MAX_ACT_LEN]
        X[i] = x_np.astype(np.float16)
        R[i] = r_np.astype(np.uint8)
        A[i, : len(acts)] = np.array(acts, dtype=np.int8)
        A_len[i] = len(acts)

    np.savez(path, X=X, R=R, A=A, A_len=A_len)
    vol.commit()
    return path


@app.function(image=image, gpu="H100", cpu=8, memory=49152, timeout=5400, volumes={"/data": vol})
def train_gpu(
    paths: list[str],
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 2e-3,
    d_model: int = 192,
    d_state: int = 64,
) -> tuple[bytes, list[str]]:
    _setup_path()
    import time

    import numpy as np
    import torch

    from krypton.grammar.compiler import actions_to_ast
    from krypton.model import KryptonModel, beam_search

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    vol.reload()
    parts = [np.load(p) for p in paths]
    X_all = np.concatenate([p["X"] for p in parts], axis=0)
    R_all = np.concatenate([p["R"] for p in parts], axis=0)
    A_all = np.concatenate([p["A"] for p in parts], axis=0)
    L_all = np.concatenate([p["A_len"] for p in parts], axis=0)

    n_total = len(X_all)
    nv = min(8000, n_total // 10)
    X_val, R_val, A_val, L_val = X_all[:nv], R_all[:nv], A_all[:nv], L_all[:nv]
    X_tr, R_tr, A_tr, L_tr = X_all[nv:], R_all[nv:], A_all[nv:], L_all[nv:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KryptonModel(d_model=d_model, d_state=d_state, n_layers=4, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    logs: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        logs.append(msg)

    log(f"Krypton v4 H100 training | params={n_params:,} | train={len(X_tr):,} | val={nv:,} | device={device}")

    rng = np.random.default_rng(42)
    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        tr_loss = 0.0
        tr_acc = 0.0
        n_steps = 0
        for start in range(0, len(X_tr), batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(X_tr[idx].astype(np.float32)).to(device, non_blocking=True)
            rb = torch.from_numpy(R_tr[idx].astype(np.int64)).to(device, non_blocking=True)
            tb = [A_tr[i, : int(L_tr[i])].tolist() for i in idx]

            opt.zero_grad(set_to_none=True)
            loss, acc = model.forward_loss(xb, tb, rune_targets=rb, rune_loss_weight=0.25, max_steps=MAX_ACT_LEN)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss += float(loss.item())
            tr_acc += acc
            n_steps += 1
        sched.step()
        tr_loss /= max(n_steps, 1)
        tr_acc /= max(n_steps, 1)

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        rune_correct = 0
        rune_total = 0
        v_steps = 0
        with torch.no_grad():
            for start in range(0, nv, batch_size):
                end = min(start + batch_size, nv)
                xb = torch.from_numpy(X_val[start:end].astype(np.float32)).to(device)
                rb = torch.from_numpy(R_val[start:end].astype(np.int64)).to(device)
                tb = [A_val[i, : int(L_val[i])].tolist() for i in range(start, end)]
                vl, va = model.forward_loss(xb, tb, rune_targets=rb, rune_loss_weight=0.25, max_steps=MAX_ACT_LEN)
                _, _, r_logits = model.encoder(xb)
                rune_correct += int((r_logits.argmax(dim=-1) == rb).sum().item())
                rune_total += int(rb.numel())
                val_loss += float(vl.item())
                val_acc += va
                v_steps += 1
        val_loss /= max(v_steps, 1)
        val_acc /= max(v_steps, 1)
        rune_acc = rune_correct / max(rune_total, 1)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {"model": best_state, "config": {"d_model": d_model, "d_state": d_state, "n_layers": 4}},
                "/data/krypton_v4_best.pt",
            )
            vol.commit()

        log(
            f"Epoch {ep:2d}/{epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.1f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.1f}% rune21_acc={rune_acc*100:5.1f}% | "
            f"{time.perf_counter()-t0:.0f}s"
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    b1, b8 = 0, 0
    n_beam = min(200, nv)
    for i in range(n_beam):
        xb = torch.from_numpy(X_val[i].astype(np.float32)).to(device)
        gold_ast = actions_to_ast(A_val[i, : int(L_val[i])].tolist())
        res = beam_search(model, xb, beam_width=8, max_steps=MAX_ACT_LEN)
        pred_asts = [r.ast for r in res]
        if pred_asts and pred_asts[0] == gold_ast:
            b1 += 1
        if gold_ast in pred_asts:
            b8 += 1
    log(f"Held-out Beam Check ({n_beam} curves): top-1={b1/n_beam*100:.1f}%, top-8={b8/n_beam*100:.1f}%")

    buf = io.BytesIO()
    torch.save(
        {
            "model": best_state,
            "config": {"d_model": d_model, "d_state": d_state, "n_layers": 4},
            "metrics": {
                "best_val_acc": best_val_acc,
                "beam1": b1 / n_beam,
                "beam8": b8 / n_beam,
                "n_train": len(X_tr),
            },
        },
        buf,
    )
    return buf.getvalue(), logs


@app.local_entrypoint()
def main(n: int = 500000, epochs: int = 18, d_model: int = 192, out: str = "models/krypton_v4.pt"):
    n_shards = max(1, n // CHUNK)
    seeds = list(range(1, n_shards + 1))
    print(f"Generating {n_shards * CHUNK:,} live Krypton v4 curves across {n_shards} Modal shards...")
    paths = sorted(list(gen_shard.map(seeds, order_outputs=False)))
    print(f"All {len(paths)} shards ready. Starting 1xH100 training (d_model={d_model}) for {epochs} epochs...")
    ckpt_bytes, logs = train_gpu.remote(paths, epochs=epochs, d_model=d_model)
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(ckpt_bytes)
    print(f"Saved trained Krypton v4 checkpoint -> {p} ({len(ckpt_bytes) / 1e6:.2f} MB)")
    print("\n".join(logs[-4:]))
