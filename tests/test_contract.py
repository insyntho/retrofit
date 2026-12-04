"""Unit tests for the sparse observation contract and CSV table loader."""

import numpy as np
import pytest

from retrofit.io import build_trace, load_csv_trace


def test_zero_preserving_normalization() -> None:
    t = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    y = np.array([10.0, 9.9, 9.8, 9.7, 9.65, 9.6])

    trace = build_trace(t, y, output_name="Glucose")

    assert trace.scale.t0 == pytest.approx(10.0)
    assert trace.scale.t_span == pytest.approx(50.0)
    assert trace.scale.y_scale == pytest.approx(10.0)
    assert trace.u_mean[0] == pytest.approx(1.0)
    assert trace.u_mean[-1] == pytest.approx(0.96)
    assert np.allclose(trace.scale.to_t(trace.tau), t)
    assert np.allclose(trace.scale.to_y(trace.u_mean), y)


def test_timestamp_and_concentration_validation() -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    with pytest.raises(ValueError, match="strictly increasing"):
        build_trace(np.array([0.0, 1.0, 1.0, 3.0, 4.0, 5.0]), y)

    with pytest.raises(ValueError, match="At least 6"):
        build_trace(t[:5], y[:5])

    with pytest.raises(ValueError, match="negative"):
        build_trace(t, np.array([1.0, -0.05, 3.0, 4.0, 5.0, 6.0]))

    trace_tiny_neg = build_trace(t, np.array([1.0, -1e-11, 3.0, 4.0, 5.0, 6.0]))
    assert trace_tiny_neg.y_raw[1, 0] == 0.0


def test_sparse_inputs_and_pooled_replicate_variance() -> None:
    t = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    y = np.array(
        [
            [0.0, 0.0],
            [2.0, 2.4],
            [np.nan, np.nan],
            [5.0, np.nan],
            [7.0, 7.2],
            [9.0, 9.0],
            [10.0, 10.0],
        ]
    )
    glucose = np.array([10.0, np.nan, np.nan, np.nan, np.nan, np.nan, 0.2])

    trace = build_trace(t, y, output_name="CO2", inputs={"Glucose": glucose})

    assert trace.t.size == 6
    assert np.array_equal(trace.obs_counts, np.array([2, 2, 1, 2, 2, 2]))
    assert trace.inputs["Glucose"][0] == pytest.approx(10.0)
    assert np.isnan(trace.inputs["Glucose"][1])
    assert trace.inputs["Glucose"][-1] == pytest.approx(0.2)

    u = trace.y_raw / 10.0
    u_mean = np.nanmean(u, axis=1)
    expected_ss = (
        (u[1, 0] - u_mean[1]) ** 2
        + (u[1, 1] - u_mean[1]) ** 2
        + (u[3, 0] - u_mean[3]) ** 2
        + (u[3, 1] - u_mean[3]) ** 2
    )
    assert trace.replicate_var == pytest.approx(expected_ss / 5.0)


def test_csv_loader_with_sparse_inputs_and_replicates() -> None:
    csv_text = "\n".join(
        [
            "time,Glucose,CO2_1,CO2_2",
            "0,10.0,0.0,0.0",
            "10,,2.0,2.2",
            "20,,4.5,",
            "30,,6.8,7.0",
            "40,,8.4,8.6",
            "50,0.5,9.5,9.7",
        ]
    )

    trace = load_csv_trace(
        csv_text,
        input_cols=["Glucose"],
        output_cols=["CO2_1", "CO2_2"],
        output_name="CO2",
    )

    assert trace.output_name == "CO2"
    assert trace.t.size == 6
    assert trace.inputs["Glucose"][0] == pytest.approx(10.0)
    assert np.isnan(trace.inputs["Glucose"][2])
    assert trace.replicate_var is not None and trace.replicate_var > 0.0
