import numpy as np

from retrofit.generator import ShapeType
from retrofit.io.contract import build_trace
from retrofit.labeler import (
    WindowLabel,
    aicc,
    candidate_windows,
    fit_type,
    label_window,
    observations,
)

NOISE = 0.01


def _noisy(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    return u + rng.normal(0.0, NOISE, size=u.shape)


def test_aicc_is_undefined_when_too_few_points() -> None:
    assert np.isinf(aicc(1.0, n_obs=5, n_params=3, var_floor=1e-6))
    assert np.isfinite(aicc(1.0, n_obs=6, n_params=3, var_floor=1e-6))


def test_exponential_window_labeled_type_against_non_nested_rivals() -> None:
    rng = np.random.default_rng(0)
    tau = np.linspace(0.0, 1.0, 18)
    u = _noisy(rng, 0.05 + 0.95 * np.exp(-5.0 * tau))
    w = label_window(
        tau,
        u,
        ShapeType.EXPONENTIAL,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(ShapeType.LINEAR, ShapeType.LOG),
    )
    assert w.label is WindowLabel.TYPE
    assert w.margin >= 4.0


def test_logistic_window_labeled_type_against_exponential_and_linear() -> None:
    rng = np.random.default_rng(1)
    tau = np.linspace(0.0, 1.0, 22)
    u = _noisy(rng, 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau - 0.5))))
    w = label_window(
        tau,
        u,
        ShapeType.LOGISTIC,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(ShapeType.EXPONENTIAL, ShapeType.LINEAR),
    )
    assert w.label is WindowLabel.TYPE


def test_few_dots_is_underdetermined_not_invalid() -> None:
    rng = np.random.default_rng(2)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.exp(-3.0 * tau))
    w = label_window(
        tau, u, ShapeType.EXPONENTIAL, 0.0, 0.16, noise=NOISE, neighbors=(ShapeType.LINEAR,)
    )
    assert w.n_obs == 4
    assert w.label is WindowLabel.UNDERDETERMINED


def test_step_jump_is_target_misfit() -> None:
    rng = np.random.default_rng(3)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.where(tau < 0.5, 0.2, 1.0))
    w = label_window(
        tau, u, ShapeType.EXPONENTIAL, 0.0, 1.0, noise=NOISE, neighbors=(ShapeType.LINEAR,)
    )
    assert w.label is WindowLabel.INVALID
    assert w.reason == "target-misfit"


def test_hill_fit_handles_replicate_timestamps() -> None:
    rng = np.random.default_rng(4)
    t = np.linspace(0.0, 10.0, 8)
    base = 0.05 + 0.9 / (1.0 + np.exp(-2.0 * (t - 5.0)))
    y = np.column_stack([base + rng.normal(0, 0.01, t.size) for _ in range(3)])
    trace = build_trace(t, np.abs(y))
    tau, u = observations(trace)
    assert tau.size == 24
    fit = fit_type(ShapeType.HILL, tau, u, var_floor=1e-8)
    assert np.isfinite(fit.rss)


def test_candidate_windows_respect_min_dots() -> None:
    tau = np.linspace(0.0, 1.0, 7)
    wins = candidate_windows(tau, min_dots=5)
    # start index i, end index j with j - i + 1 >= 5 over 7 points: 3 + 2 + 1
    assert len(wins) == 6
    assert wins[0][0] == 0.0
    assert max(b for _, b in wins) == 1.0


def test_evidence_box_reaches_into_where_rival_deviates() -> None:
    from retrofit.labeler.evidence import evidence_box, expected_window

    tau_dense = np.linspace(0.0, 1.0, 200)
    u_true = 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau_dense - 0.6)))
    dots = np.linspace(0.0, 1.0, 21)
    best, _ = evidence_box(
        tau_dense, u_true, dots, ShapeType.LOGISTIC, noise=0.01, neighbors=(ShapeType.LINEAR,)
    )
    assert best is not None
    # a straight line can only be told apart by the bend, so the box must cover the bend
    assert best.tau_start < 0.6 < best.tau_end

    # a rival that cannot be evaluated on these dots is never "beaten"
    few = expected_window(
        tau_dense,
        u_true,
        dots,
        ShapeType.LOGISTIC,
        0.4,
        0.62,
        noise=0.01,
        neighbors=(ShapeType.DAMPED_WAVE,),
    )
    assert few.n_obs == 5
    assert few.margin == float("-inf")


def test_worksheets_kinds_and_minimality() -> None:
    from retrofit.labeler.worksheets import WorksheetKind, worksheets_for_curve

    sheets = worksheets_for_curve(ShapeType.LOG, seed=3)
    kinds = {w.kind for w in sheets}
    assert WorksheetKind.OTHER_TYPE in kinds
    by_kind = {w.kind: w for w in sheets}
    if WorksheetKind.EXACT in by_kind:
        exact = by_kind[WorksheetKind.EXACT]
        assert exact.label is WindowLabel.TYPE
        # the exact box is the narrowest TYPE window, so a strictly narrower crop is not TYPE
        if WorksheetKind.NARROWER in by_kind:
            narrow = by_kind[WorksheetKind.NARROWER]
            assert narrow.tau_end - narrow.tau_start < exact.tau_end - exact.tau_start
            assert narrow.label is not WindowLabel.TYPE
    else:
        assert WorksheetKind.NON_SEPARABLE in kinds
    for w in sheets:
        if w.kind is WorksheetKind.FEATURELESS:
            assert w.label is not WindowLabel.TYPE
        d = w.to_dict()
        assert d["kind"] == w.kind.value and d["label"] == w.label.value
