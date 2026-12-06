"""Light checks of the ride-accuracy evaluation (the heavy run lives in a Colab notebook)."""

import math

import numpy as np
import torch

from retrofit.curve.ride import FREE, _ride_adaptive
from retrofit.eval.ride_accuracy import (
    N_DOTS,
    add_corner_tests,
    all_case_args,
    draw_case,
    run_case,
    summarize,
)


def test_dense_output_matches_exact_solution() -> None:
    """Between breadcrumbs the Hermite dense output follows the true solution (y' = cos x)."""
    steps = _ride_adaptive(
        lambda x, y, mode: np.array([math.cos(x)]),
        np.array([0.0]),
        0.0,
        6.0,
        pick=lambda x, y: (FREE,),
        valid=lambda x, y, mode: True,
        project=lambda x, y, mode: y,
        breaks=np.array([1.0, 2.5]),
        rtol=1e-8,
        atol=1e-8,
    )
    xs = np.linspace(0.0, 6.0, 997)
    err = max(abs(steps.dense(float(x), 0) - math.sin(x)) for x in xs)
    assert err < 1e-6
    # Running backwards gives the same function.
    back = _ride_adaptive(
        lambda x, y, mode: np.array([math.cos(x)]),
        np.array([math.sin(6.0)]),
        6.0,
        0.0,
        pick=lambda x, y: (FREE,),
        valid=lambda x, y, mode: True,
        project=lambda x, y, mode: y,
        breaks=np.array([1.0, 2.5]),
        rtol=1e-8,
        atol=1e-8,
    )
    assert np.all(np.diff(back.x) > 0.0)
    err_b = max(abs(back.dense(float(x), 0) - math.sin(x)) for x in xs)
    assert err_b < 1e-6


def test_run_case_rows_and_summary() -> None:
    args = [a for a in all_case_args(1) if a[1] in ("linear", "sqrt")]
    rows = [row for seed, typ in args for row in run_case(seed, typ)]
    assert rows and all(r["ok"] for r in rows), [r.get("error") for r in rows]
    versions = {r["version"] for r in rows}
    assert {"truth", "clean"} <= versions
    for r in rows:
        assert N_DOTS[0] <= r["dots"] <= N_DOTS[1]
        if r["version"] != "truth":
            assert 0.0 <= r["strip_disagree"] <= 1.0
    add_corner_tests(rows, alphas=(0.05, 0.2), n_sim=49, device=torch.device("cpu"))
    for r in rows:
        assert "_test" not in r and "_truth_hot" not in r
        assert 0.0 < r["p_value"] <= 1.0
        assert 0.0 <= r["a0.05_strip_disagree"] <= 1.0
        # A looser level never keeps fewer corners.
        assert r["a0.2_hot_fraction"] >= r["a0.05_hot_fraction"]
    case = draw_case(*args[0])
    assert case is not None and case["versions"][0][0] == "truth"
    summary = summarize(rows)
    assert summary["cases"] == len(args)
    assert summary["versions"]["clean"]["failed"] == 0
    assert set(summary["versions"]["clean"]["alpha"]) == {"a0.05", "a0.2"}
