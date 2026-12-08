"""Unit tests verifying all pure-math Objects, Radau integration, and Antimony output."""

import numpy as np

from lib.curve import build_curve
from lib.io import build_trace
from lib.objects import default_objects, integrate_ode


def test_all_objects_generate_valid_curves_and_antimony() -> None:
    rng = np.random.default_rng(99)
    t = np.linspace(0.0, 100.0, 18)

    objects = default_objects()
    assert len(objects) == 8
    assert {o.name for o in objects} == {
        "Linear",
        "Exponential",
        "BiExponential",
        "Logistic",
        "Hill",
        "Sqrt",
        "Log",
        "Pulse",
    }

    for obj in objects:
        y = np.maximum(obj.sample_synthetic(rng, t), 0.0)
        assert y.shape == t.shape
        assert np.all(np.isfinite(y))
        assert float(np.max(y)) > 0.0

        trace = build_trace(t, y, output_name="Signal")
        curve = build_curve(trace)
        build = obj.build_ode(trace, curve)

        assert build.theta0.size == len(build.ode.param_names)
        assert np.all(build.lower < build.upper)

        y_radau = integrate_ode(build.ode, t, build.theta0)
        assert y_radau.shape == t.shape
        assert np.all(np.isfinite(y_radau))
        assert float(np.min(y_radau)) >= 0.0

        if build.ode.fast_eval is not None:
            y_fast = build.ode.fast_eval(t, build.theta0)
            rel_err = float(np.max(np.abs(y_fast - y_radau)) / max(float(np.max(y_radau)), 1e-6))
            assert rel_err < 1e-3, f"{obj.name} fast_eval diverged from Radau: {rel_err}"

        ant = build.to_antimony(build.theta0)
        assert ant.startswith("model ")
        assert ant.endswith("\nend")
        assert "Signal" in ant
