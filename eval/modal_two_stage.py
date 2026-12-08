"""Run pytest and the strict Stage I vs Stage II benchmark on Modal.

Splits compute cleanly without wasting GPU spend:
1. ``run_pytest`` — runs the full unit + integration test suite on a 4-CPU Modal container.
2. ``eval_real_pk`` — evaluates 12 real clinical PK curves (6 Theoph oral + 6 Indometh IV)
   at 6 pins and 11 pins for Stage I alone, Stage II alone (curve=None), and Stage I -> Stage II.
3. ``eval_synthetic_chunk`` — fans out noisy synthetic curves across all 8 conference objects
   at n in {6, 10, 15, 25} pins in parallel across CPU workers.

Usage::

    uv run --with modal modal run eval/modal_two_stage.py --per-object 30
"""

from __future__ import annotations

import pickle
import zlib
from collections import defaultdict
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
    .pip_install("numpy>=2.0", "scipy>=1.14", "torch>=2.4", "pytest>=8.0", "matplotlib>=3.8")
    .env(_THREAD_ENV)
    .add_local_python_source("lib", "src", "eval")
    .add_local_dir("test", remote_path="/root/test")
)

app = modal.App("retrofit-two-stage")


@app.function(image=IMAGE, cpu=4.0, memory=4096, timeout=300, scaledown_window=2)
def run_pytest() -> tuple[int, str]:
    """Run the full pytest suite on Modal."""
    import subprocess

    proc = subprocess.run(
        ["pytest", "-q", "/root/test"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


# Real human PK datasets:
# - Theoph Subjects 1-6 (Boeckmann, Sheiner & Beal 1994; R datasets::Theoph; oral -> Pulse)
# - Indometh Subjects 1-6 (Kwan et al. 1976; R datasets::Indometh; IV -> BiExponential)
_THEOPH_SUBJECTS: dict[str, tuple[list[float], list[float]]] = {
    "Theoph-S1": (
        [0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37],
        [0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28],
    ),
    "Theoph-S2": (
        [0.0, 0.27, 0.52, 1.00, 1.92, 3.50, 5.02, 7.03, 9.00, 12.00, 24.30],
        [0.00, 1.72, 7.91, 8.31, 8.33, 6.85, 6.08, 5.40, 4.55, 3.01, 0.90],
    ),
    "Theoph-S3": (
        [0.0, 0.27, 0.58, 1.02, 2.02, 3.62, 5.08, 7.07, 9.00, 12.15, 24.17],
        [0.00, 4.40, 6.90, 8.20, 7.80, 7.50, 6.20, 5.30, 4.90, 3.70, 1.05],
    ),
    "Theoph-S4": (
        [0.0, 0.35, 0.60, 1.07, 2.13, 3.50, 5.02, 7.02, 9.02, 11.98, 24.65],
        [0.00, 1.89, 4.60, 8.60, 8.38, 7.54, 6.88, 5.78, 5.33, 4.19, 1.15],
    ),
    "Theoph-S5": (
        [0.0, 0.30, 0.52, 1.00, 2.02, 3.50, 5.02, 7.02, 9.10, 12.00, 24.35],
        [0.00, 2.02, 5.63, 11.40, 9.33, 8.74, 7.56, 7.09, 5.90, 4.37, 1.57],
    ),
    "Theoph-S6": (
        [0.0, 0.27, 0.58, 1.15, 2.03, 3.57, 5.00, 7.00, 9.22, 12.10, 23.85],
        [0.00, 1.29, 3.08, 6.44, 6.32, 5.53, 4.94, 4.02, 3.46, 2.78, 0.92],
    ),
}

_INDOMETH_T = [0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
_INDOMETH_SUBJECTS: dict[str, list[float]] = {
    "Indometh-S1": [1.50, 0.94, 0.78, 0.48, 0.37, 0.19, 0.12, 0.11, 0.08, 0.07, 0.05],
    "Indometh-S2": [2.03, 1.63, 0.71, 0.70, 0.64, 0.36, 0.32, 0.20, 0.25, 0.12, 0.08],
    "Indometh-S3": [2.72, 1.49, 1.16, 0.80, 0.80, 0.39, 0.22, 0.12, 0.11, 0.08, 0.08],
    "Indometh-S4": [1.85, 1.39, 1.02, 0.89, 0.59, 0.40, 0.16, 0.11, 0.10, 0.07, 0.07],
    "Indometh-S5": [2.05, 1.04, 0.81, 0.39, 0.30, 0.23, 0.13, 0.11, 0.08, 0.10, 0.06],
    "Indometh-S6": [2.31, 1.44, 1.03, 0.84, 0.64, 0.42, 0.24, 0.17, 0.13, 0.10, 0.09],
}


@app.function(image=IMAGE, cpu=4.0, memory=4096, timeout=300, scaledown_window=2)
def eval_real_pk() -> list[dict[str, Any]]:
    """Evaluate 12 real clinical PK curves (6 Theoph + 6 Indometh) at 6 pins and 11 pins."""
    import numpy as np

    from lib import build_trace, discover, stage1_read_shape, stage2_fit_parameters
    from lib.objects import default_objects

    objects = default_objects()
    idx6 = [0, 1, 3, 5, 8, 10]
    cases: list[tuple[str, list[float], list[float], str]] = []
    for name, (t_v, y_v) in _THEOPH_SUBJECTS.items():
        cases.append((name, t_v, y_v, "Pulse"))
    for name, y_v in _INDOMETH_SUBJECTS.items():
        cases.append((name, _INDOMETH_T, y_v, "BiExponential"))

    rows: list[dict[str, Any]] = []
    for label, t_list, y_list, expected in cases:
        t_full = np.array(t_list, dtype=np.float64)
        y_full = np.array(y_list, dtype=np.float64)
        for n_pins, sel in ((6, idx6), (11, list(range(t_full.size)))):
            trace = build_trace(t_full[sel], y_full[sel], output_name="Conc")

            # 1. Stage I alone (pure shape on pulled-taut string, zero ODE fitting)
            s1 = stage1_read_shape(trace)
            s1_ranked = s1.ranked_objects

            # 2. Stage II alone (Retrofit-independent full-catalog parameter optimizer, curve=None)
            s2_only = stage2_fit_parameters(trace, objects=objects, curve=None)
            s2_only_names = [c.object_name for c in s2_only.candidates]

            # 3. Stage I -> Stage II (top_k=3 shortlist handed to Stage II optimizer)
            pipe = discover(trace, objects=objects, top_k=3)
            pipe_names = [c.object_name for c in pipe.candidates]

            rows.append(
                {
                    "dataset": label,
                    "pins": n_pins,
                    "expected": expected,
                    "s1_top1": s1_ranked[0] if s1_ranked else "-",
                    "s1_top2": s1_ranked[:2],
                    "s1_contenders": s1.contenders,
                    "s1_status": s1.status,
                    "s1_hit1": bool(s1_ranked) and s1_ranked[0] == expected,
                    "s1_hit2": expected in s1_ranked[:2],
                    "s1_hit_set": expected in s1.contenders,
                    "s2_only_top1": s2_only_names[0] if s2_only_names else "-",
                    "s2_only_hit1": bool(s2_only_names) and s2_only_names[0] == expected,
                    "s2_only_hit2": expected in s2_only_names[:2],
                    "pipe_top1": pipe_names[0] if pipe_names else "-",
                    "pipe_hit1": bool(pipe_names) and pipe_names[0] == expected,
                    "pipe_hit2": expected in pipe_names[:2],
                    "pipe_nrmse": pipe.candidates[0].nrmse if pipe.candidates else 1.0,
                }
            )
    return rows


@app.function(image=IMAGE, cpu=4.0, memory=4096, timeout=600, scaledown_window=2)
def eval_synthetic_chunk(tasks: list[tuple[str, int, int, float]]) -> bytes:
    """Evaluate a slice of (object_name, n_pins, seed, noise_frac) synthetic curves."""
    import numpy as np

    from lib import build_trace, discover, stage1_read_shape, stage2_fit_parameters
    from lib.objects import default_objects

    objects = default_objects()
    by_name = {o.name: o for o in objects}
    rows: list[dict[str, Any]] = []

    for obj_name, n_pins, seed, noise_frac in tasks:
        rng = np.random.default_rng(seed)
        obj = by_name[obj_name]
        t_end = float(rng.uniform(10.0, 120.0))
        t_dense = np.linspace(0.0, t_end, 160)
        y_dense = np.asarray(obj.sample_synthetic(rng, t_dense), dtype=np.float64)
        y_peak = max(float(np.max(y_dense)), 1e-6)
        sigma = noise_frac * max(float(np.ptp(y_dense)), 0.1 * y_peak)

        # Sample n_pins timestamps (always include endpoints 0 and t_end)
        if n_pins > 2:
            t_int = np.sort(rng.uniform(0.02 * t_end, 0.98 * t_end, size=n_pins - 2))
            t_pins = np.concatenate([[0.0], t_int, [t_end]])
        else:
            t_pins = np.array([0.0, t_end])
        # Guarantee strictly increasing timestamps
        t_pins = np.unique(np.round(t_pins, 6))
        if t_pins.size < n_pins:
            t_pins = np.linspace(0.0, t_end, n_pins)

        y_true_pins = np.interp(t_pins, t_dense, y_dense)
        y_noisy = np.maximum(y_true_pins + rng.normal(0.0, sigma, size=t_pins.size), 0.0)
        trace = build_trace(t_pins, y_noisy, output_name="Y")

        s1 = stage1_read_shape(trace)
        s2_only = stage2_fit_parameters(trace, objects=objects, curve=None)
        pipe = discover(trace, objects=objects, top_k=3)

        s1_r = s1.ranked_objects
        s2_n = [c.object_name for c in s2_only.candidates]
        pp_n = [c.object_name for c in pipe.candidates]

        def _real_err(
            cands: tuple[Any, ...],
            td: Any = t_dense,
            yd: Any = y_dense,
            yp: float = y_peak,
        ) -> float:
            if not cands:
                return 1.0
            y_pred = np.interp(td, cands[0].t_sim, cands[0].y_sim)
            return float(np.sqrt(np.mean((y_pred - yd) ** 2)) / yp)

        rows.append(
            {
                "object": obj_name,
                "pins": n_pins,
                "s1_hit1": bool(s1_r) and s1_r[0] == obj_name,
                "s1_hit2": obj_name in s1_r[:2],
                "s1_hit_set": obj_name in s1.contenders,
                "s1_set_size": len(s1.contenders),
                "s2_only_hit1": bool(s2_n) and s2_n[0] == obj_name,
                "s2_only_hit2": obj_name in s2_n[:2],
                "s2_only_real_err": _real_err(s2_only.candidates),
                "pipe_hit1": bool(pp_n) and pp_n[0] == obj_name,
                "pipe_hit2": obj_name in pp_n[:2],
                "pipe_real_err": _real_err(pipe.candidates),
            }
        )
    return zlib.compress(pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL), level=1)


@app.local_entrypoint()
def main(
    per_object: int = 25,
    noise_frac: float = 0.025,
    pytest_only: bool = False,
) -> None:
    """Run pytest + real PK + 8-class synthetic benchmark on Modal."""
    if pytest_only:
        rc, pytest_out = run_pytest.remote()
        print("=== MODAL PYTEST ===")
        print(f"exit_code={rc}")
        print(pytest_out)
        if rc != 0:
            raise SystemExit(rc)
        return

    object_names = [
        "Linear",
        "Exponential",
        "BiExponential",
        "Sqrt",
        "Log",
        "Logistic",
        "Hill",
        "Pulse",
    ]
    pin_counts = (6, 10, 15, 25)
    all_tasks: list[tuple[str, int, int, float]] = []
    seed_i = 1000
    for n_pins in pin_counts:
        for obj_name in object_names:
            for _ in range(per_object):
                all_tasks.append((obj_name, n_pins, seed_i, noise_frac))
                seed_i += 1

    # Fan out synthetic tasks in chunks of 40 across Modal CPU workers + run pytest & PK in parallel
    chunk_size = 40
    chunks = [all_tasks[i : i + chunk_size] for i in range(0, len(all_tasks), chunk_size)]

    pytest_call = run_pytest.spawn()
    pk_call = eval_real_pk.spawn()
    synth_blobs = list(eval_synthetic_chunk.map(chunks))

    rc, pytest_out = pytest_call.get()
    pk_rows = pk_call.get()
    synth_rows: list[dict[str, Any]] = []
    for blob in synth_blobs:
        synth_rows.extend(pickle.loads(zlib.decompress(blob)))

    print("=== MODAL PYTEST ===")
    print(f"exit_code={rc}")
    print(pytest_out)
    print()

    print("=== REAL CLINICAL PK (6 Theoph oral [Pulse] + 6 Indometh IV [BiExponential]) ===")
    for n_pins in (6, 11):
        sub = [r for r in pk_rows if r["pins"] == n_pins]
        n = len(sub)
        s1_1 = sum(r["s1_hit1"] for r in sub)
        s1_2 = sum(r["s1_hit2"] for r in sub)
        s1_set = sum(r["s1_hit_set"] for r in sub)
        s2_1 = sum(r["s2_only_hit1"] for r in sub)
        s2_2 = sum(r["s2_only_hit2"] for r in sub)
        pp_1 = sum(r["pipe_hit1"] for r in sub)
        pp_2 = sum(r["pipe_hit2"] for r in sub)
        print(
            f"pins={n_pins:2d} | Stage I alone: Top1={s1_1}/{n} Top2={s1_2}/{n} "
            f"ConfSet={s1_set}/{n} | Stage II alone: Top1={s2_1}/{n} Top2={s2_2}/{n} "
            f"| Stage I->II (top3): Top1={pp_1}/{n} Top2={pp_2}/{n}"
        )
        for r in sub:
            print(
                f"  {r['dataset']:12s} exp={r['expected']:13s} "
                f"S1={r['s1_top1']:13s} set={list(r['s1_contenders'])} "
                f"S2only={r['s2_only_top1']:13s} Pipe={r['pipe_top1']:13s}"
            )
    print()

    print(
        f"=== SYNTHETIC 8-CLASS BENCHMARK ({len(synth_rows)} curves, noise={noise_frac:.1%}) ==="
    )
    print(
        "| Pins | S1 Top1 | S1 Top2 | S1 ConfSet (avg sz) | S2-only Top1 | S2-only Top2 | "
        "S1->S2 Top1 | S1->S2 Top2 | S2-only Err | S1->S2 Err |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n_pins in pin_counts:
        sub = [r for r in synth_rows if r["pins"] == n_pins]
        m = len(sub)
        s1_1 = 100.0 * sum(r["s1_hit1"] for r in sub) / m
        s1_2 = 100.0 * sum(r["s1_hit2"] for r in sub) / m
        s1_s = 100.0 * sum(r["s1_hit_set"] for r in sub) / m
        s1_sz = sum(r["s1_set_size"] for r in sub) / m
        s2_1 = 100.0 * sum(r["s2_only_hit1"] for r in sub) / m
        s2_2 = 100.0 * sum(r["s2_only_hit2"] for r in sub) / m
        pp_1 = 100.0 * sum(r["pipe_hit1"] for r in sub) / m
        pp_2 = 100.0 * sum(r["pipe_hit2"] for r in sub) / m
        e_s2 = 100.0 * sum(r["s2_only_real_err"] for r in sub) / m
        e_pp = 100.0 * sum(r["pipe_real_err"] for r in sub) / m
        print(
            f"| {n_pins:2d} | {s1_1:5.1f}% | {s1_2:5.1f}% | {s1_s:5.1f}% ({s1_sz:.2f}) | "
            f"{s2_1:5.1f}% | {s2_2:5.1f}% | {pp_1:5.1f}% | {pp_2:5.1f}% | "
            f"{e_s2:5.2f}% | {e_pp:5.2f}% |"
        )

    print("\nPer-object Stage I Top-1 / Top-2 (all pin counts pooled):")
    by_obj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in synth_rows:
        by_obj[r["object"]].append(r)
    for obj_name in object_names:
        sub = by_obj[obj_name]
        m = len(sub)
        s1_1 = 100.0 * sum(r["s1_hit1"] for r in sub) / m
        s1_2 = 100.0 * sum(r["s1_hit2"] for r in sub) / m
        s2_1 = 100.0 * sum(r["s2_only_hit1"] for r in sub) / m
        pp_1 = 100.0 * sum(r["pipe_hit1"] for r in sub) / m
        print(
            f"  {obj_name:14s}: Stage I Top1={s1_1:5.1f}% Top2={s1_2:5.1f}% | "
            f"Stage II only Top1={s2_1:5.1f}% | Stage I->II Top1={pp_1:5.1f}%"
        )
