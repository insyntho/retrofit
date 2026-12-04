"""Training loop, supervised regime routing, GPU support, and confusion evaluation."""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from retrofit.ml.dataset import SymmetricDataset, generate_symmetric_dataset
from retrofit.ml.moe import ObjectMoE
from retrofit.objects.base import Object


def _resolve_device(device: str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stratified_split(
    labels: np.ndarray,
    val_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_val = max(1, int(round(idx.size * val_frac)))
        n_val = min(n_val, max(idx.size - 1, 0))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def train_moe_from_dataset(
    dataset: SymmetricDataset,
    *,
    epochs: int = 35,
    lr: float = 2e-3,
    batch_size: int = 64,
    val_frac: float = 0.15,
    seed: int = 0,
    device: str | None = None,
) -> tuple[ObjectMoE, dict[str, float]]:
    """Train ObjectMoE on a pre-generated SymmetricDataset with supervised regime routing."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _resolve_device(device)

    train_idx, val_idx = _stratified_split(dataset.labels, val_frac, rng)
    train_ds = TensorDataset(
        torch.from_numpy(dataset.curves[train_idx]),
        torch.from_numpy(dataset.contexts[train_idx]),
        torch.from_numpy(dataset.labels[train_idx]),
        torch.from_numpy(dataset.regimes[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = ObjectMoE(dataset.object_names).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    ce_loss = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for b_curve, b_ctx, b_lbl, b_reg in train_loader:
            b_curve = b_curve.to(dev)
            b_ctx = b_ctx.to(dev)
            b_lbl = b_lbl.to(dev)
            b_reg = b_reg.to(dev)

            optimizer.zero_grad()
            logits, regime_probs = model(b_curve, b_ctx)
            loss_obj = ce_loss(logits, b_lbl)
            loss_reg = F.nll_loss(torch.log(regime_probs.clamp_min(1e-8)), b_reg)
            total_loss = loss_obj + 0.8 * loss_reg
            total_loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_c = torch.from_numpy(dataset.curves[val_idx]).to(dev)
        val_ctx = torch.from_numpy(dataset.contexts[val_idx]).to(dev)
        val_lbl = torch.from_numpy(dataset.labels[val_idx]).to(dev)
        val_reg = torch.from_numpy(dataset.regimes[val_idx]).to(dev)

        logits, regime_probs = model(val_c, val_ctx)
        top1 = float((logits.argmax(dim=-1) == val_lbl).float().mean().item())
        k_eval = min(3, len(dataset.object_names))
        top_k_idx = logits.topk(k_eval, dim=-1).indices
        top3 = float((top_k_idx == val_lbl.unsqueeze(1)).any(dim=1).float().mean().item())
        regime_acc = float((regime_probs.argmax(dim=-1) == val_reg).float().mean().item())
        entropy = float(-(regime_probs * torch.log(regime_probs + 1e-8)).sum(dim=-1).mean().item())

    metrics = {
        "top1_acc": top1,
        "top3_acc": top3,
        "regime_acc": regime_acc,
        "n_train": float(train_idx.size),
        "n_val": float(val_idx.size),
        "router_entropy": entropy,
    }
    return model, metrics


def compute_confusion_matrix(model: ObjectMoE, dataset: SymmetricDataset) -> np.ndarray:
    """Compute an (N_obj, N_obj) confusion matrix of predicted vs true Objects."""
    n_cls = len(dataset.object_names)
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        curves = torch.from_numpy(dataset.curves).to(dev)
        contexts = torch.from_numpy(dataset.contexts).to(dev)
        logits, _ = model(curves, contexts)
        preds = logits.argmax(dim=-1).cpu().numpy()

    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t_idx, p_idx in zip(dataset.labels, preds, strict=True):
        cm[int(t_idx), int(p_idx)] += 1
    return cm


def train_moe(
    objects: Sequence[Object],
    *,
    samples_per_object: int = 250,
    epochs: int = 35,
    lr: float = 2e-3,
    batch_size: int = 64,
    val_frac: float = 0.15,
    seed: int = 0,
    grid_size: int = 64,
    n_jobs: int = 1,
    device: str | None = None,
) -> tuple[ObjectMoE, dict[str, float]]:
    """Generate a symmetric dataset across objects and train a decoupled ObjectMoE."""
    dataset = generate_symmetric_dataset(
        objects,
        samples_per_object=samples_per_object,
        seed=seed,
        grid_size=grid_size,
        n_jobs=n_jobs,
    )
    return train_moe_from_dataset(
        dataset,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        val_frac=val_frac,
        seed=seed,
        device=device,
    )
