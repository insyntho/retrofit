"""End-to-end integration tests for discover(), Antimony output, MoE pruning, and OOD guard."""

import time

import numpy as np

from retrofit import build_trace, discover
from retrofit.ml import train_moe
from retrofit.objects import DampedWave, Exponential, Linear, Logistic, Pulse


def test_discover_recovers_glucose_to_co2_pulse_with_antimony() -> None:
    rng = np.random.default_rng(7)
    t = np.array([0, 4, 8, 12, 18, 25, 35, 48, 65, 85, 105, 120], dtype=float)
    y = 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t) - np.exp(-0.11 * t))
    y = np.maximum(y + rng.normal(0.0, 0.2, size=t.size), 0.0)
    glucose = np.full_like(t, np.nan)
    glucose[0] = 10.0

    trace = build_trace(t, y, output_name="CO2", inputs={"Glucose": glucose})
    res = discover(trace)

    assert res.status == "ok"
    assert res.candidates[0].object_name == "Pulse"
    assert res.candidates[0].nrmse < 0.05
    assert "Glucose -> CO2" in res.candidates[0].antimony
    assert res.next_sample_reason
    if res.next_sample_t is not None:
        assert res.next_sample_t > trace.t[0]


def test_discover_selects_logistic_and_flags_sloppy_mm() -> None:
    t_log = np.linspace(0.0, 100.0, 15)
    y_log = 10.0 / (1.0 + 19.0 * np.exp(-0.08 * t_log))
    res_log = discover(build_trace(t_log, y_log, output_name="OD600"))

    assert res_log.status == "ok"
    assert res_log.candidates[0].object_name == "Logistic"

    t_exp = np.linspace(0.0, 50.0, 14)
    y_exp = 1.0 * np.exp(-0.04 * t_exp)
    res_exp = discover(build_trace(t_exp, y_exp, output_name="Substrate"))

    assert res_exp.status == "ok"
    assert res_exp.candidates[0].object_name == "Exponential"
    mm = next(c for c in res_exp.candidates if c.object_name == "MichaelisMenten")
    assert len(mm.sloppy_params) >= 1


def test_discover_with_trained_moe_is_fast_and_accurate() -> None:
    objs = [Linear(), Exponential(), Logistic(), Pulse(), DampedWave()]
    moe, _ = train_moe(objs, samples_per_object=30, epochs=24, seed=5)

    t = np.linspace(0.0, 100.0, 15)
    y = 10.0 / (1.0 + 19.0 * np.exp(-0.08 * t))
    trace = build_trace(t, y, output_name="Growth")

    t_start = time.perf_counter()
    res = discover(trace, objects=objs, moe=moe, top_k=3)
    elapsed = time.perf_counter() - t_start

    assert elapsed < 1.5
    assert res.status == "ok"
    assert len(res.box_predictions) >= 1
    assert abs(sum(res.regime_weights.values()) - 1.0) < 1e-4
    assert res.candidates[0].object_name == "Logistic"


def test_discover_rejects_non_ode_v_shape_and_chaos() -> None:
    t_v = np.linspace(0.0, 100.0, 14)
    y_v = np.array([10, 8, 6, 4, 2, 0.5, 0.2, 0.5, 2, 4, 6, 8, 9.5, 10], dtype=float)
    res_v = discover(build_trace(t_v, y_v, output_name="VShape"))
    assert res_v.status == "none_found"

    t_sq = np.linspace(0.0, 100.0, 16)
    y_sq = np.array([1, 1, 9, 9, 1, 1, 9, 9, 1, 1, 9, 9, 1, 1, 9, 9], dtype=float)
    res_sq = discover(build_trace(t_sq, y_sq, output_name="Chaos"))
    assert res_sq.status == "none_found"


def test_discover_6dot_pulse_beats_bad_linear_fit() -> None:
    """With 6 dots, a good Pulse fit must not lose to an OOD Linear fit (33% error)."""
    import math

    from retrofit.verify.metrics import compute_aicc, compute_akaike_weights

    # Hurvich & Tsai AICc is undefined when n - (p + 1) - 1 <= 0.
    assert math.isinf(compute_aicc(rss=0.01, n_obs=6, n_params=4, y_scale=10.0, noise_var_y=0.04))
    w = compute_akaike_weights([float("inf"), float("inf")])
    assert np.allclose(w, [0.5, 0.5])

    t = np.array([0.0, 4.0, 12.0, 28.0, 60.0, 120.0], dtype=float)
    y = 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t) - np.exp(-0.11 * t))
    res = discover(build_trace(t, y, output_name="CO2"), objects=[Linear(), Pulse()])

    assert res.status in ("ok", "underdetermined")
    assert res.candidates[0].object_name == "Pulse"
    assert res.candidates[0].nrmse < 0.05
    assert all(c.object_name != "Linear" for c in res.candidates)


def test_discover_6dot_mixed_finite_and_inf_aicc_is_underdetermined() -> None:
    """6 dots: Linear adequate (~11% error, finite AICc) vs Pulse (~1% error, inf AICc).

    Pulse must NOT get weight 0: discover() must report underdetermined, list both with
    nonzero weight, and suggest a next sampling timestamp t* separating them.
    """
    import math

    # Mild arch: Linear fits at ~10-12% NRMSE (adequate, finite AICc), Pulse fits <2% (inf AICc).
    t = np.array([0.0, 10.0, 22.0, 38.0, 62.0, 100.0], dtype=float)
    y = 10.0 * (0.04 / (0.04 - 0.015)) * (np.exp(-0.015 * t) - np.exp(-0.04 * t)) + 9.0
    res = discover(
        build_trace(t, y, output_name="Y"),
        objects=[Linear(), Pulse()],
        noise_std=0.08 * float(np.max(y)),
    )

    names = {c.object_name: c for c in res.candidates}
    assert "Pulse" in names and "Linear" in names
    assert math.isfinite(names["Linear"].aicc)
    assert math.isinf(names["Pulse"].aicc)
    assert names["Pulse"].nrmse < names["Linear"].nrmse <= 0.14
    assert res.status == "underdetermined"
    assert names["Pulse"].akaike_weight > 0.0
    assert names["Linear"].akaike_weight > 0.0
    assert res.next_sample_t is not None
    assert trace_span_ok(t, res.next_sample_t)


def trace_span_ok(t: np.ndarray, t_star: float) -> bool:
    return float(t[0]) <= t_star <= float(t[-1]) * 1.25


