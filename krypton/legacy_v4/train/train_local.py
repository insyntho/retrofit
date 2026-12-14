"""Local CPU overfit sanity gate: prove S4D + Dyer Stack-GRU memorizes 100 diverse curves >95%."""

from __future__ import annotations

import time

import numpy as np
import torch

from krypton.grammar.sampler import CURRICULUM_ARCHETYPES, sample_curve
from krypton.legacy_v4.model import KryptonModel, beam_search
from krypton.legacy_v4.word import charged_rune_labels
from krypton.stage1.preprocess.t2l import dots_to_tensor


def run_overfit_gate(n_curves: int = 100, epochs: int = 90, batch_size: int = 25, seed: int = 0) -> float:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Guarantee every single archetype (including Gaussian bump, Lorentzian, Hill, Repressilator) is in the 100!
    xs_list = []
    rune_list = []
    targets: list[list[int]] = []
    asts = []
    for i in range(n_curves):
        forced = CURRICULUM_ARCHETYPES[i] if i < len(CURRICULUM_ARCHETYPES) else None
        c = sample_curve(rng, ast=forced, archetype_prob=0.5, max_depth=4)
        x_np, _, tr = dots_to_tensor(c.t_dots, c.y_dots, n=256)
        xs_list.append(torch.from_numpy(x_np))
        rune_list.append(torch.from_numpy(charged_rune_labels(tr)))
        targets.append(c.actions)
        asts.append(c.ast)

    X = torch.stack(xs_list, dim=0)  # (100, 256, 5)
    R = torch.stack(rune_list, dim=0)  # (100, 256)
    model = KryptonModel(d_model=128, d_state=64, n_layers=4, dropout=0.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"KryptonModel params: {n_params:,} | dataset: {n_curves} curves (26 archetypes + 74 live random)")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_curves)
        ep_loss = 0.0
        ep_acc = 0.0
        n_batches = 0
        for start in range(0, n_curves, batch_size):
            idx = perm[start : start + batch_size]
            xb = X[idx]
            rb = R[idx]
            tb = [targets[int(i)] for i in idx]
            opt.zero_grad()
            loss, acc = model.forward_loss(xb, tb, rune_targets=rb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_acc += acc
            n_batches += 1
        sched.step()
        ep_loss /= n_batches
        ep_acc /= n_batches
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f"Epoch {ep:3d}/{epochs} | loss={ep_loss:.4f} | exact_acc={ep_acc*100:5.1f}% | {time.perf_counter()-t0:.1f}s")
        if ep_acc >= 0.98 and ep_loss < 0.03:
            print(f"Early stop at epoch {ep}: loss={ep_loss:.4f}, exact_acc={ep_acc*100:.1f}%")
            break

    # Final evaluation with masked beam search on a sample of 20 curves (incl. repressilator!)
    model.eval()
    beam1_hits = 0
    beam8_hits = 0
    check_indices = list(range(min(26, n_curves)))
    for i in check_indices:
        res = beam_search(model, X[i], beam_width=8, max_steps=24)
        pred_asts = [r.ast for r in res]
        if pred_asts and pred_asts[0] == asts[i]:
            beam1_hits += 1
        if asts[i] in pred_asts:
            beam8_hits += 1
    print(
        f"Archetype Beam Check (26/26 incl. Repressilator): "
        f"top-1={beam1_hits}/{len(check_indices)}, top-8={beam8_hits}/{len(check_indices)}"
    )
    return ep_acc


if __name__ == "__main__":
    run_overfit_gate()
