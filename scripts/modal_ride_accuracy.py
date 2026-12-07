"""Run the stage 1-3 ride accuracy + GPU global-envelope benchmark on Modal.

Splits the workload to keep GPU spend minimal:
1. CPU containers (``run_ride_chunk``) fan out the 5,000 Tracer rides in parallel.
2. One A100-40GB container (``run_gpu_tests``) runs ONLY the batched float64 ERL
   noise tests once all rides are finished, then summarizes and exits immediately.

Usage::

    # Quick smoke test (20 cases x 5 versions = 100 rides, 199 sims)
    uv run modal run scripts/modal_ride_accuracy.py --per-type 2 --n-sim 199

    # Full 1,000-case benchmark matching notebooks/ride_accuracy_colab.ipynb
    uv run modal run scripts/modal_ride_accuracy.py --per-type 100 --n-sim 1999
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import pickle
import subprocess
import time
import zlib
from pathlib import Path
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
    .add_local_python_source("retrofit")
)

app = modal.App("retrofit-ride-accuracy")


@app.function(
    image=IMAGE,
    cpu=4.0,
    memory=4096,
    timeout=300,
    scaledown_window=2,
)
def run_ride_chunk(cases: list[tuple[int, str]]) -> bytes:
    """Ride a slice of (seed, shape_type) cases across 4 forked CPU workers."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from retrofit.eval.ride_accuracy import run_case

    workers = min(4, max(1, len(cases)))
    rows: list[dict[str, Any]] = []
    if workers == 1:
        for seed, typ in cases:
            try:
                rows.extend(run_case(seed, typ))
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "seed": seed,
                        "type": typ,
                        "version": "truth",
                        "ok": False,
                        "error": f"worker: {type(exc).__name__}: {exc}",
                    }
                )
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            futures = {pool.submit(run_case, seed, typ): (seed, typ) for seed, typ in cases}
            for fut, (seed, typ) in futures.items():
                try:
                    rows.extend(fut.result())
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        {
                            "seed": seed,
                            "type": typ,
                            "version": "truth",
                            "ok": False,
                            "error": f"worker: {type(exc).__name__}: {exc}",
                        }
                    )
    return zlib.compress(pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL), level=1)


@app.function(
    image=IMAGE,
    gpu="A100-40GB",
    cpu=2.0,
    memory=8192,
    timeout=600,
    scaledown_window=2,
)
def run_gpu_tests(
    compressed_chunks: list[bytes],
    *,
    alphas: tuple[float, ...],
    n_sim: int,
) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """Run the batched FP64 global-envelope noise test on A100 and summarize."""
    import torch

    from retrofit.curve.significance import default_device
    from retrofit.eval.ride_accuracy import add_corner_tests, summarize

    rows: list[dict[str, Any]] = []
    for blob in compressed_chunks:
        rows.extend(pickle.loads(zlib.decompress(blob)))

    device = default_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    batch_size = (
        64
        if (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 30e9)
        else 32
    )

    t0 = time.perf_counter()
    add_corner_tests(rows, alphas=alphas, n_sim=n_sim, device=device, batch_size=batch_size)
    gpu_seconds = time.perf_counter() - t0

    summary = summarize(rows)

    buf = io.BytesIO()
    keys = sorted({k for r in rows for k in r})
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text_fh:
            writer = csv.DictWriter(text_fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    info = {
        "device": str(device),
        "gpu_name": gpu_name,
        "batch_size": batch_size,
        "rows": len(rows),
        "gpu_seconds": round(gpu_seconds, 2),
    }
    return summary, buf.getvalue(), info


def _git_commit() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:  # noqa: BLE001
        return "unknown"


def _print_summary(summary: dict[str, Any]) -> None:
    def med(q: dict[str, float] | None) -> str:
        return f"{q['median']:.2f}" if q else "  - "

    def pct(v: float | None) -> str:
        return f"{v:.0%}" if v is not None else " - "

    print("RAW FEATURES (ruler strip) vs truth features, medians")
    print(
        f"{'version':12s} {'failed':>6s} {'strip!=truth':>12s} "
        f"{'hot IoU':>8s} {'hot frac':>8s} {'segments':>8s}"
    )
    for ver, b in summary["versions"].items():
        o = b["overall"]
        print(
            f"{ver:12s} {b['failed']:6d} {med(o['strip_disagree']):>12s} {med(o['hot_iou']):>8s} "
            f"{med(o['hot_fraction']):>8s} {med(o['segments']):>8s}"
        )

    print("\nNONLINEAR curves only: coverage (lift) | landmark (lift) | precision (lift)")
    for ver, b in summary["versions"].items():
        nl = b["nonlinear"]
        print(
            f"{ver:12s} {med(nl['box_coverage'])} ({med(nl['box_coverage_lift']):>5s})  "
            f"{med(nl['landmark_hit'])} ({med(nl['landmark_hit_lift']):>5s})  "
            f"{med(nl['hot_precision'])} ({med(nl['hot_precision_lift']):>5s})"
        )

    print(
        "\nfeature strength (smallest per-point null rank, median): "
        + "  ".join(
            f"{ver} {med(b['overall']['min_strength'])}"
            for ver, b in summary["versions"].items()
        )
    )

    print("\nTESTED FEATURES per alpha: strip!=truth (median) | any surviving | test rejects")
    for ver, b in summary["versions"].items():
        line = f"{ver:12s}"
        for a, d in b["alpha"].items():
            line += (
                f"  {a}: {med(d['strip_disagree'])} {pct(d['any_share']):>4s} "
                f"{pct(d['reject_share']):>4s}"
            )
        print(line)

    print(
        "\nLINEAR false alarms: share with any surviving feature at a0.05 "
        "(raw | a0.05 any | reject)"
    )
    for ver, b in summary["versions"].items():
        lv = b["linear_variants"]
        pl, dr = lv["pure_linear"], lv["delayed_ramp"]
        print(
            f"  {ver:12s} pure rising/falling: raw={pct(pl.get('raw_any_share'))} "
            f"a0.05={pct(pl['a0.05']['any_share'])} | {pct(pl['a0.05']['reject_share'])}"
            f"   delayed ramp: raw={pct(dr.get('raw_any_share'))} "
            f"a0.05={pct(dr['a0.05']['any_share'])} | {pct(dr['a0.05']['reject_share'])}"
        )

    print("\nreadings vs truth (median correlation):")
    for ver, b in summary["versions"].items():
        if ver == "truth":
            continue
        print(
            f"  {ver:12s} "
            + "  ".join(
                f"{r}={med(b['overall'][r + '_corr'])}"
                for r in (
                    "coaster_speed",
                    "coaster_tan",
                    "coaster_norm",
                    "swing_x",
                    "swing_y",
                    "ruler",
                )
            )
        )

    print("\nstrip disagreement by shape type (median): raw | alpha=0.05")
    for ver in ("clean", "noise-0.025"):
        print(" ", ver)
        for typ, d in summary["versions"][ver]["by_type"].items():
            print(
                f"    {typ:18s} {med(d['strip_disagree'])} | "
                f"{med(d.get('a0.05', {}).get('strip_disagree'))}"
            )

    print("\nstrip disagreement by dot count (a0.05 median):")
    for ver in ("clean", "noise-0.025", "noise-0.045"):
        b = summary["versions"][ver]
        print(
            f"  {ver:12s} "
            + "  ".join(f"{k}: {med(v['a0.05'])}" for k, v in b["by_dots"].items())
        )

    print(
        f"\nnoise test time per ride: median "
        f"{med(summary['versions']['clean']['overall']['test_seconds'])} s"
    )
    for ver, b in summary["versions"].items():
        if b["errors"]:
            print(f"\nerrors in {ver}:", b["errors"])


@app.local_entrypoint()
def main(
    per_type: int = 100,
    seed: int = 0,
    n_sim: int = 1999,
    chunks: int = 10,
    out_dir: str = "/tmp/retrofit_modal_eval",
) -> None:
    """Fan out CPU rides on Modal, run batched A100 noise tests, and save artifacts locally."""
    from retrofit.eval.ride_accuracy import N_DOTS, N_TRUTH, NOISE_LEVELS, all_case_args

    alphas = (0.01, 0.025, 0.05, 0.1, 0.2)
    commit = _git_commit()
    args = all_case_args(per_type, seed=seed)
    n_chunks = min(max(1, chunks), len(args))
    sliced = [args[i::n_chunks] for i in range(n_chunks)]

    print(
        f"commit={commit} | {len(args)} cases across {n_chunks} x 4-vCPU Modal workers | "
        f"N_SIM={n_sim} on A100-40GB"
    )
    t0 = time.perf_counter()
    compressed_chunks = list(run_ride_chunk.map(sliced))
    t_rides = time.perf_counter() - t0
    total_mb = sum(len(b) for b in compressed_chunks) / 1e6
    print(f"CPU rides finished in {t_rides:.1f} s ({total_mb:.1f} MB compressed)")

    t1 = time.perf_counter()
    summary, csv_gz, info = run_gpu_tests.remote(
        compressed_chunks, alphas=alphas, n_sim=n_sim
    )
    t_gpu_wall = time.perf_counter() - t1
    t_total = time.perf_counter() - t0

    summary["meta"] = {
        "commit": commit,
        "per_type": per_type,
        "seed": seed,
        "chunks": n_chunks,
        "ride_seconds": round(t_rides, 1),
        "gpu_seconds": info["gpu_seconds"],
        "gpu_wall_seconds": round(t_gpu_wall, 1),
        "run_minutes": round(t_total / 60, 2),
        "noise_levels": list(NOISE_LEVELS),
        "dots": list(N_DOTS),
        "truth_samples": N_TRUTH,
        "n_sim": n_sim,
        "alphas": list(alphas),
        "device": info["device"],
        "gpu_name": info["gpu_name"],
        "batch_size": info["batch_size"],
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "ride_accuracy_summary.json"
    rows_path = out / "ride_accuracy_rows.csv.gz"
    summary_path.write_text(json.dumps(summary, indent=1))
    rows_path.write_bytes(csv_gz)

    print(
        f"GPU tests ({info['gpu_name']}, batch={info['batch_size']}): "
        f"{info['rows']} tests x {n_sim} sims in {info['gpu_seconds']:.1f} s "
        f"(wall {t_gpu_wall:.1f} s) | total {t_total:.1f} s\n"
    )
    _print_summary(summary)
    print(
        f"\nsaved {os.path.getsize(summary_path) // 1024} KB -> {summary_path}\n"
        f"saved {os.path.getsize(rows_path) // 1024} KB -> {rows_path}"
    )
