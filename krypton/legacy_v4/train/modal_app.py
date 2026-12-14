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
    from krypton.legacy_v4.word import charged_rune_labels
    from krypton.stage1.preprocess.t2l import dots_to_tensor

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


@app.function(image=image, gpu="A100", cpu=8, memory=49152, timeout=7200, volumes={"/data": vol})
def train_gpu(
    paths: list[str],
    epochs: int = 16,
    batch_size: int = 2048,
    lr: float = 3e-3,
    d_model: int = 192,
    d_state: int = 64,
    resume_path: str = "",
    start_epoch: int = 1,
) -> tuple[bytes, list[str]]:
    _setup_path()
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch

    from krypton.grammar.compiler import actions_to_ast
    from krypton.legacy_v4.model import KryptonModel, beam_search
    from krypton.legacy_v4.model.folder import compile_teacher_forcing_plan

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

    logs: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        logs.append(msg)

    t_plan = time.perf_counter()
    # Compile teacher-forcing plans in parallel chunks across 8 CPUs!
    def _compile_split(A_sp: np.ndarray, L_sp: np.ndarray) -> dict[str, np.ndarray]:
        n_sp = len(L_sp)
        n_workers = 8
        slices = [(i * n_sp // n_workers, (i + 1) * n_sp // n_workers) for i in range(n_workers)]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            sub = list(ex.map(lambda ab: compile_teacher_forcing_plan(A_sp[ab[0]:ab[1]], L_sp[ab[0]:ab[1]], max_steps=MAX_ACT_LEN), slices))
        max_T = max(s["actions"].shape[1] for s in sub)
        out: dict[str, np.ndarray] = {}
        for k in sub[0]:
            padded = []
            for s in sub:
                arr = s[k]
                if arr.shape[1] < max_T:
                    pad_w = [(0, 0), (0, max_T - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
                    arr = np.pad(arr, pad_w, mode="constant")
                padded.append(arr)
            out[k] = np.concatenate(padded, axis=0)
        return out

    plan_tr = _compile_split(A_tr, L_tr)
    plan_val = _compile_split(A_val, L_val)
    log(f"Compiled teacher-forcing plans in {time.perf_counter() - t_plan:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KryptonModel(d_model=d_model, d_state=d_state, n_layers=4, dropout=0.05).to(device)
    best_val_acc = -1.0
    best_state = None
    if resume_path and pathlib.Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"Resumed weights from {resume_path} at epoch {start_epoch}/{epochs}")

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(max(0, start_epoch - 1)):
        sched.step()

    # Preload entire 500K dataset directly into A100 VRAM (~1.6 GB!) -> ZERO PCIe bottleneck!
    t_load = time.perf_counter()
    X_tr_g = torch.from_numpy(X_tr).to(device)  # float16
    R_tr_g = torch.from_numpy(R_tr).to(device)  # uint8
    X_val_g = torch.from_numpy(X_val).to(device)
    R_val_g = torch.from_numpy(R_val).to(device)

    def _plan_to_gpu(p: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        out_p = {}
        for k, v in p.items():
            if k in ("actions", "top1_slot", "top2_slot", "parent_slot"):
                out_p[k] = torch.from_numpy(v.astype(np.int16)).to(device)
            elif k == "depth_feat":
                out_p[k] = torch.from_numpy(v.astype(np.float16)).to(device)
            else:
                out_p[k] = torch.from_numpy(v).to(device)
        return out_p

    plan_tr_g = _plan_to_gpu(plan_tr)
    plan_val_g = _plan_to_gpu(plan_val)
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    log(
        f"Krypton v4 A100 VRAM-resident training | params={n_params:,} | bs={batch_size} | "
        f"train={len(X_tr):,} | val={nv:,} | VRAM={vram_gb:.2f}GB ({time.perf_counter()-t_load:.1f}s)"
    )

    t0 = time.perf_counter()
    use_bf16 = device.type == "cuda"

    for ep in range(start_epoch, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr_g), device=device)
        tr_loss_acc = torch.zeros((), device=device)
        tr_acc_acc = torch.zeros((), device=device)
        n_steps = 0
        for start in range(0, len(X_tr_g), batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_g[idx].float()
            rb = R_tr_g[idx]
            pb = {k: v[idx] for k, v in plan_tr_g.items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, acc = model.forward_loss_compiled(xb, pb, rune_targets=rb, rune_loss_weight=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss_acc += loss.detach()
            tr_acc_acc += acc.detach()
            n_steps += 1
        sched.step()
        tr_loss = float((tr_loss_acc / max(n_steps, 1)).item())
        tr_acc = float((tr_acc_acc / max(n_steps, 1)).item())

        model.eval()
        val_loss_acc = torch.zeros((), device=device)
        val_acc_acc = torch.zeros((), device=device)
        rune_correct = torch.zeros((), device=device, dtype=torch.long)
        rune_total = 0
        v_steps = 0
        with torch.no_grad():
            for start in range(0, nv, batch_size):
                end = min(start + batch_size, nv)
                sl = slice(start, end)
                xb = X_val_g[sl].float()
                rb = R_val_g[sl]
                pb = {k: v[sl] for k, v in plan_val_g.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vl, va = model.forward_loss_compiled(xb, pb, rune_targets=rb, rune_loss_weight=0.25)
                    _, _, r_logits = model.encoder(xb)
                rune_correct += (r_logits.argmax(dim=-1) == rb.long()).sum()
                rune_total += int(rb.numel())
                val_loss_acc += vl
                val_acc_acc += va
                v_steps += 1
        val_loss = float((val_loss_acc / max(v_steps, 1)).item())
        val_acc = float((val_acc_acc / max(v_steps, 1)).item())
        rune_acc = float(rune_correct.item()) / max(rune_total, 1)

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
        xb = X_val_g[i].float()
        gold_ast = actions_to_ast(A_val[i, : int(L_val[i])].tolist())
        res = beam_search(model, xb, beam_width=8, max_steps=MAX_ACT_LEN)
        pred_asts = [r.ast for r in res]
        if pred_asts and pred_asts[0] == gold_ast:
            b1 += 1
        if gold_ast in pred_asts:
            b8 += 1
    log(f"Held-out Beam Check ({n_beam} curves): top-1={b1/n_beam*100:.1f}%, top-8={b8/n_beam*100:.1f}%")

    final_payload = {
        "model": best_state,
        "config": {"d_model": d_model, "d_state": d_state, "n_layers": 4},
        "metrics": {
            "best_val_acc": best_val_acc,
            "beam1": b1 / n_beam,
            "beam8": b8 / n_beam,
            "n_train": len(X_tr),
        },
    }
    torch.save(final_payload, "/data/krypton_v4_final.pt")
    pathlib.Path("/data/krypton_v4_logs.txt").write_text("\n".join(logs) + "\n")
    vol.commit()

    buf = io.BytesIO()
    torch.save(final_payload, buf)
    return buf.getvalue(), logs


@app.local_entrypoint()
def main(
    n: int = 500000,
    epochs: int = 16,
    batch_size: int = 2048,
    lr: float = 3e-3,
    d_model: int = 192,
    resume_path: str = "",
    start_epoch: int = 1,
    skip_gen: bool = False,
    spawn: bool = False,
    out: str = "models/krypton_v4.pt",
):
    n_shards = max(1, n // CHUNK)
    seeds = list(range(1, n_shards + 1))
    if skip_gen:
        paths = [f"/data/krypton_v4_shard_{s:05d}.npz" for s in seeds]
        print(f"Using {len(paths)} existing shards on Modal volume.")
    else:
        print(f"Ensuring {n_shards * CHUNK:,} live Krypton v4 curves across {n_shards} Modal shards...")
        paths = sorted(list(gen_shard.map(seeds, order_outputs=False)))
    print(
        f"All {len(paths)} shards ready. Starting 1xA100 VRAM-resident BF16 training "
        f"(d_model={d_model}, bs={batch_size}, lr={lr}, ep={start_epoch}..{epochs})..."
    )
    if spawn:
        fc = train_gpu.spawn(
            paths,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            d_model=d_model,
            resume_path=resume_path,
            start_epoch=start_epoch,
        )
        print(f"Spawned detached train_gpu call: {fc.object_id}")
        return
    ckpt_bytes, logs = train_gpu.remote(
        paths,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        d_model=d_model,
        resume_path=resume_path,
        start_epoch=start_epoch,
    )
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(ckpt_bytes)
    print(f"Saved trained Krypton v4 checkpoint -> {p} ({len(ckpt_bytes) / 1e6:.2f} MB)")
    print("\n".join(logs[-4:]))
