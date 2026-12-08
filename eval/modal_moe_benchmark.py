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
    .add_local_python_source("lib", "src", "eval")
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
    with_real: bool = True,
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

    real_rows: list[dict[str, Any]] = []
    if with_real:
        print()
        real_rows = _evaluate_real_pk(model, objects)
        _print_real_pk(real_rows)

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
        "real_pk": real_rows,
    }


def _evaluate_real_pk(model: Any, objects: Any) -> list[dict[str, Any]]:
    """Stage I (MoE + Runes) then Stage II (params) on the 12 real clinical PK curves."""
    import numpy as np

    from eval.pk_data import pk_cases
    from lib import build_trace, read_string_shape, stage1_read_shape, stage2_fit_parameters

    rows: list[dict[str, Any]] = []
    for label, t_list, y_list, expected in pk_cases():
        t_full = np.asarray(t_list, dtype=np.float64)
        y_full = np.asarray(y_list, dtype=np.float64)
        idx6 = np.unique(np.linspace(0, t_full.size - 1, 6).round().astype(int))
        for pins, sel in (("6", idx6), ("11", np.arange(t_full.size))):
            trace = build_trace(t_full[sel], y_full[sel], output_name="Conc")

            # Stage I: the learned MoE ranker plus the analytic Rune reader on the same string.
            s1 = stage1_read_shape(trace, moe=model)
            rune_shape = read_string_shape(s1.curve)

            # Stage II: pure parameter optimization, shape Stage I hands over as a hint only.
            s2 = stage2_fit_parameters(trace, objects=objects, curve=s1.curve)
            names = [c.object_name for c in s2.candidates]
            top = s2.candidates[0] if s2.candidates else None
            exp_fit = next((c for c in s2.candidates if c.object_name == expected), None)

            rows.append(
                {
                    "dataset": label,
                    "pins": pins,
                    "expected": expected,
                    "moe_top1": s1.ranked_objects[0] if s1.ranked_objects else "-",
                    "moe_top2": list(s1.ranked_objects[:2]),
                    "moe_hit1": bool(s1.ranked_objects) and s1.ranked_objects[0] == expected,
                    "moe_hit2": expected in s1.ranked_objects[:2],
                    "rune_top1": rune_shape.primary_object,
                    "rune_hit1": rune_shape.primary_object == expected,
                    "s2_top1": names[0] if names else "-",
                    "s2_top3": names[:3],
                    "s2_hit1": bool(names) and names[0] == expected,
                    "s2_hit3": expected in names[:3],
                    "expected_rank": (names.index(expected) + 1) if expected in names else -1,
                    "nrmse": float(top.nrmse) if top is not None else float("nan"),
                    "expected_nrmse": (
                        float(exp_fit.nrmse) if exp_fit is not None else float("nan")
                    ),
                    "chi2_nu": float(top.chi2_nu) if top is not None else float("nan"),
                    "aicc": float(top.aicc) if top is not None else float("nan"),
                    "params": (
                        {
                            name: round(float(v), 5)
                            for name, v in zip(top.param_names, top.theta, strict=True)
                        }
                        if top is not None
                        else {}
                    ),
                }
            )
    return rows


def _print_real_pk(rows: list[dict[str, Any]]) -> None:
    """Print Stage I shape hits and Stage II parameter estimates for the real PK curves."""
    print("=== REAL PK: Stage I shape -> Stage II params ===")
    print(
        f"{'dataset':12s} {'pins':>4s} {'expected':13s} {'MoE top1':13s} {'Rune top1':13s} "
        f"{'S2 top1':13s} {'rank':>4s} {'nrmse':>6s} {'exp.nrmse':>9s} params"
    )
    for r in rows:
        params = " ".join(f"{k}={v:.3g}" for k, v in r["params"].items())
        print(
            f"{r['dataset']:12s} {r['pins']:>4s} {r['expected']:13s} {r['moe_top1']:13s} "
            f"{r['rune_top1']:13s} {r['s2_top1']:13s} {r['expected_rank']:>4d} "
            f"{r['nrmse']:6.3f} {r['expected_nrmse']:9.3f} {params}"
        )
    for pins in ("6", "11"):
        sub = [r for r in rows if r["pins"] == pins]
        n = max(len(sub), 1)
        print(
            f"pins={pins:>2s}: MoE top1 {sum(r['moe_hit1'] for r in sub)}/{n}, "
            f"top2 {sum(r['moe_hit2'] for r in sub)}/{n} | "
            f"Rune top1 {sum(r['rune_hit1'] for r in sub)}/{n} | "
            f"S2 top1 {sum(r['s2_hit1'] for r in sub)}/{n}, "
            f"top3 {sum(r['s2_hit3'] for r in sub)}/{n}"
        )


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
