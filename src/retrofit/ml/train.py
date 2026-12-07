"""Training loop for ObjectMoE supporting both hard labels and labeler-verdict abstention."""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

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
    use_verdict_supervision: bool = True,
) -> tuple[ObjectMoE, dict[str, float]]:
    """Train ObjectMoE with built-in normalization and optional labeler-verdict supervision.

    When ``use_verdict_supervision=True`` and ``dataset.soft_targets`` / ``dataset.identifiable``
    are provided, trains the class experts against the labeler's soft Akaike target distribution
    and trains ``ident_head`` via BCE against ``identifiable`` (1 for TYPE, 0 for UNDERDETERMINED
    or INVALID).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _resolve_device(device)

    train_idx, val_idx = _stratified_split(dataset.labels, val_frac, rng)
    tr_curves = dataset.curves[train_idx]
    tr_ctx = dataset.contexts[train_idx]
    ch_mean = tr_curves.mean(axis=(0, 2), keepdims=True)
    ch_std = tr_curves.std(axis=(0, 2), keepdims=True) + 1e-6
    ctx_mean = tr_ctx.mean(axis=0, keepdims=True)
    ctx_std = tr_ctx.std(axis=0, keepdims=True) + 1e-6

    model = ObjectMoE(dataset.object_names).to(dev)
    model.set_normalization(ch_mean, ch_std, ctx_mean, ctx_std)

    has_verdicts = (
        use_verdict_supervision
        and dataset.soft_targets is not None
        and dataset.identifiable is not None
    )

    x_tr = torch.from_numpy(tr_curves).to(dev)
    c_tr = torch.from_numpy(tr_ctx).to(dev)
    y_tr = torch.from_numpy(dataset.labels[train_idx]).to(dev)
    r_tr = torch.from_numpy(dataset.regimes[train_idx]).to(dev)
    q_tr = (
        torch.from_numpy(dataset.soft_targets[train_idx]).to(dev)
        if has_verdicts and dataset.soft_targets is not None
        else None
    )
    id_tr = (
        torch.from_numpy(dataset.identifiable[train_idx]).to(dev)
        if has_verdicts and dataset.identifiable is not None
        else None
    )

    val_c = torch.from_numpy(dataset.curves[val_idx]).to(dev)
    val_ctx = torch.from_numpy(dataset.contexts[val_idx]).to(dev)
    val_lbl = torch.from_numpy(dataset.labels[val_idx]).to(dev)
    val_reg = torch.from_numpy(dataset.regimes[val_idx]).to(dev)
    val_id = (
        torch.from_numpy(dataset.identifiable[val_idx]).to(dev)
        if has_verdicts and dataset.identifiable is not None
        else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    ce_loss = nn.CrossEntropyLoss()
    n_tr = x_tr.shape[0]

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for i0 in range(0, n_tr, batch_size):
            ib = perm[i0 : i0 + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits, regime_probs, ident_logit = model.forward_with_ident(x_tr[ib], c_tr[ib])
            if q_tr is not None and id_tr is not None:
                log_p = F.log_softmax(logits, dim=-1)
                loss_obj = -(q_tr[ib] * log_p).sum(dim=-1).mean()
                loss_ident = F.binary_cross_entropy_with_logits(ident_logit, id_tr[ib])
            else:
                loss_obj = ce_loss(logits, y_tr[ib])
                loss_ident = torch.zeros((), device=dev)
            loss_reg = F.nll_loss(torch.log(regime_probs.clamp_min(1e-8)), r_tr[ib])
            total_loss = loss_obj + 0.5 * loss_ident + 0.4 * loss_reg
            total_loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        logits, regime_probs, ident_logit = model.forward_with_ident(val_c, val_ctx)
        top1 = float((logits.argmax(dim=-1) == val_lbl).float().mean().item())
        k_eval = min(3, len(dataset.object_names))
        top_k_idx = logits.topk(k_eval, dim=-1).indices
        top3 = float((top_k_idx == val_lbl.unsqueeze(1)).any(dim=1).float().mean().item())
        regime_acc = float((regime_probs.argmax(dim=-1) == val_reg).float().mean().item())
        entropy = float(-(regime_probs * torch.log(regime_probs + 1e-8)).sum(dim=-1).mean().item())
        ident_acc = (
            float(((torch.sigmoid(ident_logit) >= 0.5).float() == val_id).float().mean().item())
            if val_id is not None
            else float("nan")
        )

    metrics = {
        "top1_acc": top1,
        "top3_acc": top3,
        "regime_acc": regime_acc,
        "n_train": float(train_idx.size),
        "n_val": float(val_idx.size),
        "router_entropy": entropy,
        "ident_acc": ident_acc,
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
    use_labeler: bool = False,
) -> tuple[ObjectMoE, dict[str, float]]:
    """Generate a symmetric Curve dataset across objects and train a decoupled ObjectMoE."""
    dataset = generate_symmetric_dataset(
        objects,
        samples_per_object=samples_per_object,
        seed=seed,
        grid_size=grid_size,
        n_jobs=n_jobs,
        use_labeler=use_labeler,
    )
    return train_moe_from_dataset(
        dataset,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        val_frac=val_frac,
        seed=seed,
        device=device,
        use_verdict_supervision=use_labeler,
    )
