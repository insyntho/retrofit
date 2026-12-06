"""Corner significance: batched pipeline equals the app, ERL envelope keeps its contract."""

import numpy as np
import torch

from retrofit.curve import CurveConfig, build_curve
from retrofit.curve.geometry import talbot_aspect
from retrofit.curve.significance import (
    _talbot_batched,
    batched_bends,
    corner_test_curve,
    erl_envelope,
)
from retrofit.io import build_trace

_CPU = torch.device("cpu")
_T = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0])
_C = np.array([0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28])


def test_batched_pipeline_matches_the_app() -> None:
    """Banking and |bend| at the breadcrumbs equal build_curve + ExactPath, row by row."""
    for refine in (0, 1):
        curve = build_curve(
            build_trace(_T, _C, output_name="c"), config=CurveConfig(bspline_refine=refine)
        )
        tr, ride = curve.trace, curve.ride
        assert ride is not None
        x = torch.as_tensor(tr.tau, dtype=torch.float64)
        y = torch.as_tensor(np.stack([tr.u_mean, tr.u_mean[::-1]]), dtype=torch.float64)
        a = _talbot_batched(x, y).numpy()
        assert abs(a[0] / talbot_aspect(tr.tau, tr.u_mean) - 1.0) < 1e-12
        assert abs(a[1] / talbot_aspect(tr.tau, tr.u_mean[::-1]) - 1.0) < 1e-12
        bend = batched_bends(tr.tau, tr.u_mean, ride.time, degree=3, refine=refine, device=_CPU)
        k_app = np.abs(ride.bend)
        assert float(np.max(np.abs(bend[0].numpy() - k_app) / np.maximum(1.0, k_app))) < 1e-9


def test_erl_envelope_has_intrinsic_graphical_interpretation() -> None:
    """GET Definition 2.1: a function leaves the envelope iff its ERL measure is below the
    cut, and the data leaving it means p <= alpha."""
    rng = np.random.default_rng(1)
    funcs = rng.standard_normal((400, 30)).cumsum(axis=1)
    funcs[0] += np.linspace(0.0, 4.0, 30)  # the data drifts up
    alphas = (0.01, 0.05, 0.2)
    env = erl_envelope(funcs, alphas)
    s = funcs.shape[0]
    assert np.all((env.measure >= 0.0) & (env.measure < 1.0))
    for alpha in alphas:
        outside = np.any(funcs > env.upper[alpha][None, :], axis=1)
        levels = np.unique(env.measure)
        below = np.array([np.sum(env.measure < v) for v in levels])
        cut = levels[below <= alpha * s].max()
        assert np.array_equal(outside, env.measure < cut)
        assert np.sum(outside) <= alpha * s
        if outside[0]:
            assert env.p_value <= alpha


def test_corner_test_on_clean_and_straight_data() -> None:
    """A clean peak is a real corner; a straight line has none to test."""
    peak = build_curve(build_trace(_T, _C, output_name="c"))
    test = corner_test_curve(peak, alphas=(0.05,), n_sim=199, seed=0, device=_CPU)
    assert test.p_value <= 0.05
    assert test.segments[0.05]
    assert peak.ride is not None
    for a, b in test.segments[0.05]:
        assert any(h0 <= a and b <= h1 for h0, h1 in peak.ride.hot_segments())

    t = np.linspace(0.0, 10.0, 12)
    line = build_curve(build_trace(t, 1.0 + 0.3 * t, output_name="c"))
    test = corner_test_curve(line, alphas=(0.05,), n_sim=199, seed=0, device=_CPU)
    assert test.segments[0.05] == ()
