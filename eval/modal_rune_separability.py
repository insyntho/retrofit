"""Run the Monte-Carlo rune separability matrix on Modal (7 lightweight CPU containers).

Fans out 1 container per conference rune (4 vCPU each) so 100 curves/rune across
n = 6, 10, 15, 25 finishes in ~20-30s instead of minutes locally.

Usage::

    uv run --with modal modal run eval/modal_rune_separability.py \\
        --curves-per-rune 100 --noise 0.045
"""

from __future__ import annotations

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
    .add_local_python_source("src", "lib", "eval")
)

app = modal.App("retrofit-rune-separability")


@app.function(
    image=IMAGE,
    cpu=4.0,
    memory=2048,
    timeout=300,
    scaledown_window=2,
)
def run_rune_slice(
    rune_key: str,
    n_list: list[int],
    curves_per_rune: int,
    noise_frac: float,
    delta: float,
    seed: int,
) -> dict[int, list[dict]]:
    """Evaluate all n in n_list for one conference rune using 4 local worker processes."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from eval.rune_separability import _eval_one_curve
    from src.gen.types import resolve_rune

    rune = resolve_rune(rune_key)
    ss = np.random.SeedSequence(seed)
    out: dict[int, list[dict]] = {}
    ctx = mp.get_context("fork")

    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        for n_pts in n_list:
            child_seeds = ss.spawn(curves_per_rune)
            tasks = [
                (rune, n_pts, noise_frac, delta, int(cs.generate_state(1)[0])) for cs in child_seeds
            ]
            outcomes = list(pool.map(_eval_one_curve, tasks))
            out[n_pts] = [
                {
                    "true_rune": o.true_rune.key,
                    "verdict": str(o.verdict),
                    "reason": o.reason,
                    "pair_status": {k.key: v for k, v in o.pair_status.items()},
                    "nucleus_separated": o.nucleus_separated,
                    "plausible_set": [r.key for r in o.plausible_set],
                }
                for o in outcomes
            ]
    return out


@app.local_entrypoint()
def main(
    curves_per_rune: int = 100,
    noise: float = 0.045,
    delta: float = 4.0,
    seed: int = 2026,
    n_csv: str = "6,10,15,25",
) -> None:
    import time

    import numpy as np

    from eval.rune_separability import CurveOutcome, format_report
    from src.gen.labeler.label import WindowLabel
    from src.gen.types import CONFERENCE_RUNES, resolve_rune

    n_list = [int(x.strip()) for x in n_csv.split(",") if x.strip()]
    t0 = time.perf_counter()
    rune_seeds = [
        int(cs.generate_state(1)[0])
        for cs in np.random.SeedSequence(seed).spawn(len(CONFERENCE_RUNES))
    ]
    call_args = [
        (r.key, n_list, curves_per_rune, noise, delta, r_seed)
        for r, r_seed in zip(CONFERENCE_RUNES, rune_seeds, strict=True)
    ]

    results: dict[int, list[CurveOutcome]] = {n: [] for n in n_list}
    for slice_res in run_rune_slice.starmap(call_args):
        for n_pts, rows in slice_res.items():
            for row in rows:
                results[n_pts].append(
                    CurveOutcome(
                        true_rune=resolve_rune(row["true_rune"]),
                        verdict=WindowLabel(row["verdict"]),
                        reason=row["reason"],
                        pair_status={resolve_rune(k): v for k, v in row["pair_status"].items()},
                        nucleus_separated=bool(row["nucleus_separated"]),
                        plausible_set=tuple(resolve_rune(k) for k in row["plausible_set"]),
                    )
                )

    elapsed = time.perf_counter() - t0
    print(format_report(results, noise_frac=noise, delta=delta))
    print(f"Completed on Modal ({len(CONFERENCE_RUNES)} CPU containers) in {elapsed:.1f}s.")
