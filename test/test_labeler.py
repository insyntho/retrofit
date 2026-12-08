import numpy as np

from lib.io.contract import build_trace
from src.gen import (
    LOG_LOG,
    LOG_X,
    LOG_Y,
    LOG_Y_DIFF,
    LOG_Y_OSC,
    LOGIT,
    PLAIN,
    RUNES,
)
from src.gen.labeler import (
    WindowLabel,
    aicc,
    candidate_windows,
    fit_rune,
    label_window,
    observations,
)

NOISE = 0.01


def _noisy(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    return u + rng.normal(0.0, NOISE, size=u.shape)


def test_aicc_is_undefined_when_too_few_points() -> None:
    assert np.isinf(aicc(1.0, n_obs=5, n_params=3, var_floor=1e-6))
    assert np.isfinite(aicc(1.0, n_obs=6, n_params=3, var_floor=1e-6))


def test_log_y_window_labeled_type_against_non_nested_and_nested_rivals() -> None:
    rng = np.random.default_rng(0)
    tau = np.linspace(0.0, 1.0, 18)
    u = _noisy(rng, 0.05 + 0.95 * np.exp(-5.0 * tau))
    w = label_window(
        tau,
        u,
        LOG_Y,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(PLAIN, LOG_X, LOGIT, LOG_Y_OSC),
    )
    assert w.label is WindowLabel.TYPE


def test_logit_window_labeled_type_against_log_y_and_plain() -> None:
    rng = np.random.default_rng(1)
    tau = np.linspace(0.0, 1.0, 22)
    u = _noisy(rng, 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau - 0.5))))
    w = label_window(
        tau,
        u,
        LOGIT,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(LOG_Y, PLAIN),
    )
    assert w.label is WindowLabel.TYPE


def test_osc_window_labeled_type_against_pulse_and_monotone_rivals() -> None:
    rng = np.random.default_rng(5)
    tau = np.linspace(0.0, 1.0, 22)
    u = _noisy(rng, 0.55 + 0.42 * np.exp(-1.5 * tau) * np.cos(2.0 * np.pi * 2.2 * tau + 0.4))
    w = label_window(
        tau,
        u,
        LOG_Y_OSC,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(LOG_Y_DIFF, LOG_Y, LOGIT, PLAIN),
    )
    assert w.label is WindowLabel.TYPE
    osc_fit = next(f for f in w.fits if f.rune == LOG_Y_OSC)
    assert osc_fit.size_params.size == 3
    assert osc_fit.shape_params.size == 2


def test_small_n_is_underdetermined_not_invalid() -> None:
    rng = np.random.default_rng(2)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.exp(-3.0 * tau))
    w = label_window(tau, u, LOG_Y, 0.0, 0.16, noise=NOISE, neighbors=(PLAIN,))
    assert w.n_obs == 4
    assert w.label is WindowLabel.UNDERDETERMINED

    # With n = 7 dots, 5-param osc cannot be evaluated -> underdetermined against full RUNES.
    tau7 = np.linspace(0.0, 1.0, 7)
    u7 = _noisy(rng, 0.1 + 0.9 * np.exp(-3.0 * tau7))
    rivals = tuple(r for r in RUNES if r != LOG_Y)
    w7 = label_window(tau7, u7, LOG_Y, 0.0, 1.0, noise=NOISE, neighbors=rivals)
    assert w7.label is WindowLabel.UNDERDETERMINED
    assert w7.reason == "rival-not-evaluable"


def test_step_jump_is_target_misfit() -> None:
    rng = np.random.default_rng(3)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.where(tau < 0.5, 0.2, 1.0))
    w = label_window(tau, u, LOG_Y, 0.0, 1.0, noise=NOISE, neighbors=(PLAIN,))
    assert w.label is WindowLabel.INVALID
    assert w.reason == "target-misfit"


def test_logit_multi_form_and_power_fit_size_shape_split_with_replicates() -> None:
    rng = np.random.default_rng(4)
    t = np.linspace(0.0, 10.0, 8)
    x = t / 10.0
    base = 0.05 + 0.9 * (x**4.0) / (0.35**4.0 + x**4.0)
    y = np.column_stack([base + rng.normal(0, 0.01, t.size) for _ in range(3)])
    trace = build_trace(t, np.abs(y))
    tau, u = observations(trace)
    assert tau.size == 24

    fit = fit_rune(LOGIT, tau, u, var_floor=1e-8)
    assert np.isfinite(fit.rss)
    assert fit.size_params.size == 2
    assert fit.shape_params.size in (2, 3)

    p_fit = fit_rune(LOG_LOG, tau, np.sqrt(0.05 + tau), var_floor=1e-8)
    assert np.isfinite(p_fit.rss)
    assert p_fit.rss < 1e-4
    assert p_fit.size_params.size == 2
    assert p_fit.shape_params.size == 2


def test_candidate_windows_respect_min_dots() -> None:
    tau = np.linspace(0.0, 1.0, 7)
    wins = candidate_windows(tau, min_dots=5)
    # start index i, end index j with j - i + 1 >= 5 over 7 points: 3 + 2 + 1
    assert len(wins) == 6
    assert wins[0][0] == 0.0
    assert max(b for _, b in wins) == 1.0


def test_evidence_box_reaches_into_where_rival_deviates() -> None:
    from src.gen.labeler.evidence import evidence_box, expected_window

    tau_dense = np.linspace(0.0, 1.0, 200)
    u_true = 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau_dense - 0.6)))
    dots = np.linspace(0.0, 1.0, 21)
    best, _ = evidence_box(tau_dense, u_true, dots, LOGIT, noise=0.01, neighbors=(PLAIN,))
    assert best is not None
    # a straight line can only be told apart by the bend, so the box must cover the bend
    assert best.tau_start < 0.6 < best.tau_end

    # a 4-parameter rival (pulse) cannot be evaluated on 5 dots and is never "beaten"
    few = expected_window(
        tau_dense,
        u_true,
        dots,
        LOGIT,
        0.4,
        0.62,
        noise=0.01,
        neighbors=(LOG_Y_DIFF,),
    )
    assert few.n_obs == 5
    assert few.margin == float("-inf")


def test_worksheets_kinds_and_minimality() -> None:
    from src.gen.labeler.worksheets import WorksheetKind, worksheets_for_curve

    sheets = worksheets_for_curve(LOG_X, seed=3)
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
