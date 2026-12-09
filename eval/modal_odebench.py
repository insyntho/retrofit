"""Run the full ODEBench through Stage I (shape) and Stage II (params) on Modal.

ODEBench (d'Ascoli et al. 2024; ``GPBench/ODEBench``) is 63 ODE systems: 23 x 1-D, 28 x 2-D,
10 x 3-D and 2 x 4-D, each with parameter sets and two initial conditions. This script:

1. integrates every (system, constants, initial condition) with ``solve_ivp`` exactly as the
   ODEBench config does (LSODA, rtol 1e-5, atol 1e-7, t in [0, 10], 150 dense samples);
2. for every state variable, samples 6 and 11 pins with additive noise, builds a ``TraceData``
   and runs Stage I (Rune confidence set on the pulled-taut string);
3. runs Stage II on the Stage-I shortlist (top-2) plus the known in-catalog family when one
   exists, and records the fitted Object, its parameters and the fit NRMSE.

Only 7 of the 63 systems are strictly inside our 8-Object catalog (all 1-D): ids 1, 3, 6, 9,
12, 20, 22. For those the report checks whether the confidence set contains the right family.
For the other 56 it reports the M-open behaviour: does the reader abstain, what does it pick,
and how well can the catalog approximate the trajectory at all.

Usage::

    uv run --with modal modal run eval/modal_odebench.py
"""

from __future__ import annotations

import math
import pickle
import re
import zlib
from collections import Counter
from typing import Any

import modal

_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

# Pinned ODEBench revision so the benchmark is reproducible.
_ODEBENCH_SHA = "4cab6369135be24a6b15444f12671861fd32fd44"
_ODEBENCH_URL = f"https://raw.githubusercontent.com/GPBench/ODEBench/{_ODEBENCH_SHA}/odebench/strogatz_equations.py"

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=2.0", "scipy>=1.14", "torch>=2.4")
    .env(_THREAD_ENV)
    .add_local_python_source("lib")
)

app = modal.App("retrofit-odebench")

# The only ODEBench systems that are exactly one of our 8 Object families (all 1-D).
IN_CATALOG: dict[int, str] = {
    1: "Exponential",
    3: "Logistic",
    6: "Logistic",
    9: "Exponential",
    12: "Logistic",
    20: "Hill",
    22: "Hill",
}

_T_SPAN = (0.0, 10.0)
_N_DENSE = 150


def _load_equations() -> list[dict[str, Any]]:
    """Load the pinned ODEBench equation table (public benchmark data)."""
    import urllib.request

    with urllib.request.urlopen(_ODEBENCH_URL, timeout=60) as fh:
        src = fh.read().decode("utf-8")
    ns: dict[str, Any] = {}
    exec(compile(src, "odebench_strogatz_equations", "exec"), ns)  # noqa: S102 - pinned data file
    return list(ns["equations"])


def _compile_rhs(eq_str: str, consts: list[float]) -> Any:
    """Compile one ODEBench equation string into a numpy right-hand side."""
    import numpy as np

    pieces: list[str] = []
    for piece in eq_str.split("|"):
        src = piece.replace("^", "**")
        for i, c in enumerate(consts):
            src = re.sub(rf"\bc_{i}\b", repr(float(c)), src)
        src = re.sub(r"\bx_(\d+)\b", r"xv[\1]", src)
        pieces.append(src)
    body = "np.array([" + ", ".join(pieces) + "], dtype=np.float64)"
    ns = {
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "pi": np.pi,
        "cot": lambda z: 1.0 / np.tan(z),
        "sinh": np.sinh,
        "cosh": np.cosh,
        "arctan": np.arctan,
    }
    return eval(f"lambda xv: {body}", ns)  # noqa: S307 - pinned public benchmark expressions


def _run_trajectory(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Simulate one ODEBench trajectory and run Stage I -> Stage II on each state variable."""
    import numpy as np
    from scipy.integrate import solve_ivp

    from lib.io.contract import build_trace
    from lib.objects.registry import default_objects
    from lib.verify.discover import stage1_read_shape, stage2_fit_parameters

    eq = task["equation"]
    consts = eq["consts"][task["const_idx"]]
    y0 = eq["init"][task["init_idx"]]
    rhs = _compile_rhs(eq["eq"], consts)
    t_dense = np.linspace(_T_SPAN[0], _T_SPAN[1], _N_DENSE, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    try:
        sol = solve_ivp(
            lambda _t, xv: rhs(xv),
            _T_SPAN,
            np.asarray(y0, dtype=np.float64),
            method="LSODA",
            t_eval=t_dense,
            rtol=1e-5,
            atol=1e-7,
        )
    except Exception as exc:  # noqa: BLE001 - bad ODEBench systems are part of the test
        return [{"system": eq["id"], "desc": eq["eq_description"], "dim": eq["dim"],
                 "const_idx": task["const_idx"], "init_idx": task["init_idx"],
                 "species": -1, "pins": -1, "error": f"integrate: {exc}"}]
    if not sol.success or sol.y.shape[1] < 20:
        return [{"system": eq["id"], "desc": eq["eq_description"], "dim": eq["dim"],
                 "const_idx": task["const_idx"], "init_idx": task["init_idx"],
                 "species": -1, "pins": -1,
                 "error": f"integrate: {sol.message}"}]

    catalog = {o.name: o for o in default_objects()}
    expected = IN_CATALOG.get(eq["id"]) if eq["dim"] == 1 else None

    for species in range(eq["dim"]):
        y_raw = np.asarray(sol.y[species], dtype=np.float64)
        if not np.all(np.isfinite(y_raw)):
            continue
        shift = min(0.0, float(np.min(y_raw)))
        y_pos = y_raw - shift
        amp = float(np.ptp(y_pos))
        if amp <= 1e-12:
            continue

        for n_pins in task["pins"]:
            pin_idx = np.unique(np.linspace(0, y_pos.size - 1, n_pins).round().astype(int))
            if pin_idx.size < 6:
                continue
            t_pins = sol.t[pin_idx]
            y_clean = y_pos[pin_idx]
            rng = np.random.default_rng(task["seed"] + 1000 * eq["id"] + 10 * species + n_pins)
            y_noisy = np.maximum(
                y_clean + rng.normal(0.0, task["noise"] * float(np.ptp(y_clean)), size=pin_idx.size),
                0.0,
            )
            try:
                trace = build_trace(t_pins, y_noisy, output_name="X")
                s1 = stage1_read_shape(trace)
            except Exception as exc:  # noqa: BLE001
                rows.append({"system": eq["id"], "desc": eq["eq_description"], "dim": eq["dim"],
                             "const_idx": task["const_idx"], "init_idx": task["init_idx"],
                             "species": species, "pins": n_pins, "error": f"stage1: {exc}"})
                continue

            ranked = list(s1.ranked_objects)
            shortlist = [catalog[name] for name in ranked[:2] if name in catalog]
            if expected is not None and expected in catalog and catalog[expected] not in shortlist:
                shortlist.append(catalog[expected])
            try:
                s2 = stage2_fit_parameters(trace, objects=shortlist, curve=s1.curve)
            except Exception as exc:  # noqa: BLE001
                s2 = None
                s2_error = f"stage2: {exc}"
            else:
                s2_error = ""

            names = [c.object_name for c in s2.candidates] if s2 is not None else []
            top = s2.candidates[0] if (s2 is not None and s2.candidates) else None
            rows.append(
                {
                    "system": eq["id"],
                    "desc": eq["eq_description"],
                    "dim": eq["dim"],
                    "const_idx": task["const_idx"],
                    "init_idx": task["init_idx"],
                    "species": species,
                    "pins": int(pin_idx.size),
                    "expected": expected,
                    "s1_status": s1.status,
                    "s1_top1": ranked[0] if ranked else "-",
                    "s1_top2": ranked[:2],
                    "s1_contenders": list(s1.contenders),
                    "s1_rune": s1.string_shape.primary_rune.key,
                    "s1_nrmse": float(s1.string_shape.matches[0].string_nrmse),
                    "s1_hit1": bool(expected is not None and ranked and ranked[0] == expected),
                    "s1_hit_set": bool(expected is not None and expected in s1.contenders),
                    "s2_top1": names[0] if names else "-",
                    "s2_top3": names[:3],
                    "s2_nrmse": float(top.nrmse) if top is not None else float("nan"),
                    "s2_expected_rank": (names.index(expected) + 1)
                    if expected is not None and expected in names
                    else -1,
                    "s2_params": (
                        {k: round(float(v), 5) for k, v in zip(top.param_names, top.theta, strict=True)}
                        if top is not None
                        else {}
                    ),
                    "error": s2_error,
                }
            )
    return rows


@app.function(
    image=IMAGE,
    cpu=2.0,
    memory=4096,
    timeout=2400,
    scaledown_window=2,
)
def eval_chunk(tasks: list[dict[str, Any]]) -> bytes:
    """Evaluate a slice of ODEBench trajectories and return compressed rows."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        rows.extend(_run_trajectory(task))
    return zlib.compress(pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL), level=1)


def _summarize(rows: list[dict[str, Any]], pin_counts: tuple[int, ...]) -> None:
    """Print the in-catalog hit rates and the M-open behaviour by dimension."""
    ok = [r for r in rows if "error" not in r or not r["error"]]
    errors = [r for r in rows if r.get("error")]
    print(f"curves: {len(rows)} total, {len(ok)} evaluated, {len(errors)} errors")
    if errors:
        print("  first errors:", [e["error"] for e in errors[:3]])

    in_cat = [r for r in ok if r.get("expected")]
    m_open = [r for r in ok if not r.get("expected")]
    print()
    print("=== IN-CATALOG (7 ODEBench systems exactly inside our 8 Objects) ===")
    for pins in pin_counts:
        sub = [r for r in in_cat if r["pins"] == pins]
        n = max(len(sub), 1)
        print(
            f"  pins={pins:2d}: n={len(sub):3d} | Stage I top1 {sum(r['s1_hit1'] for r in sub)}/{n}"
            f"  in confidence set {sum(r['s1_hit_set'] for r in sub)}/{n}"
            f" | Stage II top1 {sum(r['s2_top1'] == r['expected'] for r in sub)}/{n}"
        )

    print()
    print("=== M-OPEN (the other 56 systems: no correct Object in our catalog) ===")
    for dim in sorted({r["dim"] for r in m_open}):
        sub = [r for r in m_open if r["dim"] == dim]
        if not sub:
            continue
        status = Counter(r["s1_status"] for r in sub)
        top = Counter(r["s1_top1"] for r in sub).most_common(3)
        nrmse = [r["s2_nrmse"] for r in sub if math.isfinite(r["s2_nrmse"])]
        med = float(np_median(nrmse)) if nrmse else float("nan")
        print(
            f"  dim={dim}: n={len(sub):4d} | Stage I ok={status.get('ok', 0)}"
            f" underdetermined={status.get('underdetermined', 0)}"
            f" | top1 {top} | Stage II median NRMSE={med:.3f}"
        )

    print()
    print("=== Stage II fit quality by dimension (all systems) ===")
    for dim in sorted({r["dim"] for r in ok}):
        sub = [r["s2_nrmse"] for r in ok if r["dim"] == dim and math.isfinite(r["s2_nrmse"])]
        if not sub:
            continue
        arr = sorted(sub)
        q = lambda f: arr[min(len(arr) - 1, int(f * (len(arr) - 1)))]  # noqa: E731
        print(
            f"  dim={dim}: n={len(arr):4d} | NRMSE p25={q(0.25):.3f} median={q(0.5):.3f}"
            f" p75={q(0.75):.3f} p90={q(0.9):.3f}"
        )


def np_median(values: list[float]) -> float:
    """Median without importing numpy in the local client."""
    arr = sorted(values)
    n = len(arr)
    if n == 0:
        return float("nan")
    mid = n // 2
    return float(arr[mid]) if n % 2 else 0.5 * (arr[mid - 1] + arr[mid])


@app.local_entrypoint()
def main(
    noise_frac: float = 0.025,
    chunk_size: int = 6,
    pins: str = "6,11",
) -> None:
    """Fan ODEBench trajectories across Modal workers and print the aggregate report."""
    import json
    from pathlib import Path

    pin_counts = tuple(sorted({int(v) for v in pins.split(",") if v.strip()}))
    equations = _load_equations()
    tasks: list[dict[str, Any]] = []
    for eq in equations:
        for const_idx in range(len(eq["consts"])):
            for init_idx in range(len(eq["init"])):
                tasks.append(
                    {
                        "equation": eq,
                        "const_idx": const_idx,
                        "init_idx": init_idx,
                        "pins": pin_counts,
                        "noise": noise_frac,
                        "seed": 7,
                    }
                )
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    print(
        f"ODEBench: {len(equations)} systems, {len(tasks)} trajectories, "
        f"{len(chunks)} chunks of <= {chunk_size}, pins={pin_counts}, noise={noise_frac:.1%}"
    )

    rows: list[dict[str, Any]] = []
    for blob in eval_chunk.map(chunks):
        rows.extend(pickle.loads(zlib.decompress(blob)))

    _summarize(rows, pin_counts)
    out = Path("/tmp/opencode/odebench_rows.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nfull rows written to {out}")
