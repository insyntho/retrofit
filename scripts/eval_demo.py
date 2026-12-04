"""Train or load ObjectMoE, evaluate curated + random cases, and plot reality overlays."""

import argparse
import time
from pathlib import Path

from retrofit.eval import build_curated_cases, evaluate_cases, sample_random_cases
from retrofit.ml import load_moe, save_moe, train_moe
from retrofit.objects import default_objects
from retrofit.viz import plot_eval_outcomes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Retrofit with α/θ/β and reality overlays"
    )
    parser.add_argument("--samples-per-object", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--random-cases", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out", type=str, default="eval_reality_overlay.png")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    objects = default_objects()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else None

    if ckpt_path is not None and ckpt_path.is_file():
        moe, metrics = load_moe(ckpt_path)
        print(f"Loaded checkpoint {ckpt_path} -> metrics={metrics}")
    else:
        t0 = time.perf_counter()
        moe, metrics = train_moe(
            objects,
            samples_per_object=args.samples_per_object,
            epochs=args.epochs,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Trained {len(objects)}-Object MoE in {elapsed:.1f}s -> "
            f"top1={metrics['top1_acc']:.1%}, top3={metrics['top3_acc']:.1%}, "
            f"regime={metrics['regime_acc']:.1%}"
        )
        if ckpt_path is not None:
            save_moe(moe, ckpt_path, metrics)
            print(f"Saved checkpoint to {ckpt_path}")

    cases = build_curated_cases(seed=args.seed)
    if args.random_cases > 0:
        cases.extend(sample_random_cases(objects, n_cases=args.random_cases, seed=args.seed + 100))

    outcomes = evaluate_cases(cases, objects=objects, moe=moe, top_k=5)

    print(
        f"\n{'Case':34s} | {'Truth':15s} | {'MoE Top1':15s} | "
        f"{'Winner':15s} | {'Match':5s} | {'Real Err':8s} | {'Fut Err':8s} | {'Time':6s}"
    )
    print("-" * 124)
    for out in outcomes:
        c = out.case
        res = out.discovery
        truth = c.true_object or "OOD"
        moe_guess = res.box_predictions[0].top_object if res.box_predictions else "-"
        winner = (
            "NONE_FOUND"
            if res.status == "none_found"
            else (res.candidates[0].object_name if res.candidates else "-")
        )
        match_str = "OK" if out.matched_truth else ("TOP3" if out.top3_matched else "MISS")
        r_err = f"{out.reality_nrmse:.1%}" if out.reality_nrmse is not None else "-"
        f_err = f"{out.future_nrmse:.1%}" if out.future_nrmse is not None else "-"
        row = (
            f"{c.title[:34]:34s} | {truth[:15]:15s} | {moe_guess[:15]:15s} | "
            f"{winner[:15]:15s} | {match_str:5s} | {r_err:>8s} | "
            f"{f_err:>8s} | {out.elapsed_s:5.2f}s"
        )
        print(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_eval_outcomes(outcomes)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved visual overlay sheet to {out_path}")


if __name__ == "__main__":
    main()
