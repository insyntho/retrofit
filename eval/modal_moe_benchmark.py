"""Train ObjectMoE on a large balanced synthetic set on Modal and print the confusion matrix.

The default is 10,000 examples per Object (8 Objects -> 80,000 curves), generated from the
Stage-I string workbench and trained on one A100. Everything happens inside a single Modal
function so the run is fully self-contained and terminates with the function timeout.

Usage::

    uv run --with modal modal run eval/modal_moe_benchmark.py
    uv run --with modal modal run eval/modal_moe_benchmark.py --samples-per-object 200  # smoke

The script prints a true-vs-predicted confusion matrix plus per-class precision/recall and
the overall accuracy, so "did it identify it right" is directly readable.
"""

from __future__ import annotations

from typing import Any

import modal

_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.0", "scipy>=1.14", "torch>=2.4")
    .env(_THREAD_ENV)
    .add_local_python_source("lib", "src")
)

app = modal.App("retrofit-moe-benchmark")


@app.function(
    image=IMAGE,
    cpu=32.0,
    gpu="A100-40GB",
    memory=16384,
    timeout=5400,
    scaledown_window=2,
)
def train_and_evaluate(
    samples_per_object: int = 10_000,
    epochs: int = 35,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate the balanced dataset, train ObjectMoE, and score a held-out confusion matrix."""
    import time

    import numpy as np
    import torch

    from lib.objects import default_objects
    from src.model.dataset import SymmetricDataset, generate_symmetric_dataset
    from src.model.train import _stratified_split, compute_confusion_matrix, train_moe_from_dataset

    objects = default_objects()
    t0 = time.perf_counter()
    ds = generate_symmetric_dataset(
        objects,
        samples_per_object=samples_per_object,
        seed=seed,
        n_jobs=-1,
    )
    gen_seconds = time.perf_counter() - t0

    rng = np.random.default_rng(seed)
    tr_idx, va_idx = _stratified_split(ds.labels, 0.15, rng)
    train_ds = SymmetricDataset(
        curves=ds.curves[tr_idx],
        contexts=ds.contexts[tr_idx],
        labels=ds.labels[tr_idx],
        object_names=ds.object_names,
    )
    val_ds = SymmetricDataset(
        curves=ds.curves[va_idx],
        contexts=ds.contexts[va_idx],
        labels=ds.labels[va_idx],
        object_names=ds.object_names,
    )

    t1 = time.perf_counter()
    model, metrics = train_moe_from_dataset(
        train_ds,
        epochs=epochs,
        seed=seed,
        device="cuda",
        use_verdict_supervision=False,
    )
    train_seconds = time.perf_counter() - t1

    cm = compute_confusion_matrix(model, val_ds)
    n_cls = cm.shape[0]
    row_tot = cm.sum(axis=1)
    col_tot = cm.sum(axis=0)
    diag = np.diag(cm)
    recall = np.divide(diag, row_tot, out=np.zeros(n_cls), where=row_tot > 0)
    precision = np.divide(diag, col_tot, out=np.zeros(n_cls), where=col_tot > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(n_cls),
        where=(precision + recall) > 0,
    )
    accuracy = float(diag.sum() / max(cm.sum(), 1))

    # Top-3 accuracy on the same held-out set (a confusion matrix only shows top-1).
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(val_ds.curves).to(dev),
            torch.from_numpy(val_ds.contexts).to(dev),
        )
        top3 = logits.topk(min(3, n_cls), dim=-1).indices.cpu().numpy()
    labels = val_ds.labels
    top3_acc = float(np.mean([lab in row for lab, row in zip(labels, top3, strict=True)]))

    print(f"dataset: {samples_per_object} per Object x {len(objects)} = {ds.curves.shape[0]}")
    print(f"train={train_ds.curves.shape[0]}  val={val_ds.curves.shape[0]}")
    print(f"generate={gen_seconds:.1f}s  train={train_seconds:.1f}s  gpu={torch.cuda.get_device_name(0)}")
    print()
    _print_confusion(cm, ds.object_names)
    print()
    print(f"{'class':14s} {'recall':>7s} {'precision':>9s} {'f1':>7s} {'support':>8s}")
    for i, name in enumerate(ds.object_names):
        print(
            f"{name:14s} {recall[i]:7.3f} {precision[i]:9.3f} {f1[i]:7.3f} {int(row_tot[i]):8d}"
        )
    print(f"\ntop-1 accuracy = {accuracy:.4f}   top-3 accuracy = {top3_acc:.4f}")
    print(f"macro recall = {float(np.mean(recall)):.4f}   macro f1 = {float(np.mean(f1)):.4f}")

    return {
        "object_names": list(ds.object_names),
        "confusion": cm.tolist(),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "f1": f1.tolist(),
        "support": row_tot.tolist(),
        "accuracy": accuracy,
        "top3_accuracy": top3_acc,
        "n_train": int(train_ds.curves.shape[0]),
        "n_val": int(val_ds.curves.shape[0]),
        "gen_seconds": float(gen_seconds),
        "train_seconds": float(train_seconds),
        "val_metrics": metrics,
    }


def _print_confusion(cm: Any, names: tuple[str, ...]) -> None:
    """Print a readable true (rows) vs predicted (columns) confusion matrix."""
    short = [n[:6] for n in names]
    header = "true \\ pred".ljust(12) + "".join(f"{s:>8s}" for s in short) + f"{'total':>8s}"
    print(header)
    print("-" * len(header))
    for i, name in enumerate(names):
        row = "".join(f"{int(v):8d}" for v in cm[i])
        print(f"{name[:11]:11s} " + row + f"{int(cm[i].sum()):8d}")


@app.local_entrypoint()
def main(
    samples_per_object: int = 10_000,
    epochs: int = 35,
    seed: int = 0,
) -> None:
    """Run the benchmark on Modal and keep the returned report locally."""
    res = train_and_evaluate.remote(
        samples_per_object=samples_per_object,
        epochs=epochs,
        seed=seed,
    )
    print()
    print("returned report keys:", ", ".join(sorted(res)))
