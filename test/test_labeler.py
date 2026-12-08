import numpy as np

import src.gen.labeler as labeler_mod
from lib.io.contract import build_trace
from src.gen import Chart, Rune, XAxis, YAxis, frontier_runes
from src.gen.labeler import (
    WindowLabel,
    aicc,
    build_combo_form,
    candidate_windows,
    factor_confidence_sets,
    fit_rune,
    label_window,
    observations,
    verdict_from_margins,
)

NOISE = 0.01


def _noisy(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    return u + rng.normal(0.0, NOISE, size=u.shape)


def test_no_legacy_runefit_or_type_symbols() -> None:
    assert not hasattr(labeler_mod, "RuneFit")
    assert not hasattr(labeler_mod, "TypeFit")
    assert not hasattr(labeler_mod, "fit_type")
    assert not hasattr(WindowLabel, "TYPE")


def test_aicc_is_undefined_when_too_few_points() -> None:
    assert np.isinf(aicc(1.0, n_obs=5, n_params=3, var_floor=1e-6))
    assert np.isfinite(aicc(1.0, n_obs=6, n_params=3, var_floor=1e-6))


def test_log_y_window_labeled_rune_against_nested_and_non_nested_rivals() -> None:
    rng = np.random.default_rng(0)
    tau = np.linspace(0.0, 1.0, 18)
    u = _noisy(rng, 0.05 + 0.95 * np.exp(-5.0 * tau))
    target = Rune(YAxis.LOG, XAxis.PLAIN, 1, False)
    w = label_window(
        tau,
        u,
        target,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(
            Rune("plain", "plain", 1, False),
            Rune("plain", "log", 1, False),
            Rune("logit", "plain", 1, False),
            Rune("log", "plain", 1, True),
        ),
    )
    assert w.label is WindowLabel.RUNE


def test_two_exp_unconstrained_recovers_pulse_without_sign_modifier() -> None:
    rng = np.random.default_rng(8)
    tau = np.linspace(0.0, 1.0, 20)
    raw = np.exp(-1.5 * tau) - np.exp(-8.0 * tau)
    u = _noisy(rng, raw / float(np.max(raw)))
    target = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    w = label_window(
        tau,
        u,
        target,
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(
            Rune("log", "plain", 1, False),
            Rune("logit", "plain", 1, False),
            Rune("plain", "plain", 1, True),
            Rune("log", "plain", 1, True),
        ),
    )
    assert w.label is WindowLabel.RUNE
    t_fit = next(f for f in w.fits if f.rune == target)
    assert float(t_fit.size_params[0]) * float(t_fit.size_params[1]) < 0.0


def test_sustained_and_damped_waves_separate_and_respect_osc_envelope() -> None:
    rng = np.random.default_rng(5)
    tau = np.linspace(0.0, 1.0, 22)

    r_sus = Rune(YAxis.PLAIN, XAxis.PLAIN, 1, True)
    r_dmp = Rune(YAxis.LOG, XAxis.PLAIN, 1, True)
    r_two = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    r_plain = Rune(YAxis.PLAIN, XAxis.PLAIN, 1, False)

    u_sus = _noisy(rng, 0.5 + 0.45 * np.cos(2.0 * np.pi * 2.1 * tau + 0.3))
    w_sus = label_window(
        tau, u_sus, r_sus, 0.0, 1.0, noise=NOISE, neighbors=(r_dmp, r_two, r_plain)
    )
    assert w_sus.label is WindowLabel.RUNE

    u_dmp = _noisy(rng, 0.55 + 0.42 * np.exp(-1.8 * tau) * np.cos(2.0 * np.pi * 2.2 * tau + 0.4))
    w_dmp = label_window(
        tau, u_dmp, r_dmp, 0.0, 1.0, noise=NOISE, neighbors=(r_sus, r_two, r_plain)
    )
    assert w_dmp.label is WindowLabel.RUNE
    osc_fit = next(f for f in w_dmp.fits if f.rune == r_dmp)
    assert osc_fit.size_params.size == 3
    assert osc_fit.shape_params.size == 2


def test_factor_confidence_sets_identify_y_even_when_logit_x_ties() -> None:
    rng = np.random.default_rng(1)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau - 0.5))))
    fits = tuple(fit_rune(r, tau, u, var_floor=1e-6) for r in frontier_runes())
    conf = factor_confidence_sets(fits, delta=4.0)
    assert conf.y_axes == {YAxis.LOGIT}
    assert conf.charts == {Chart.LOGIT}
    assert conf.m_values == {1}
    assert conf.osc_values == {False}


def test_combo_form_evaluates_drift_plus_oscillation() -> None:
    combo = Rune("plain", "plain", 1, False) + Rune("plain", "plain", 1, True)
    form = build_combo_form(combo)
    x = np.linspace(0.0, 1.0, 20)
    u = 0.2 + 0.4 * x + 0.3 * np.cos(2.0 * np.pi * 2.0 * x)
    starts = form.starts(x, u)
    assert starts and form.n_size == 4 and form.n_shape == 1
    assert np.all(np.isfinite(form.evaluate(x, starts[0])))


def test_small_n_is_underdetermined_not_invalid() -> None:
    rng = np.random.default_rng(2)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.exp(-3.0 * tau))
    r_log_y = Rune("log", "plain", 1, False)
    w = label_window(
        tau, u, r_log_y, 0.0, 0.16, noise=NOISE, neighbors=(Rune("plain", "plain", 1, False),)
    )
    assert w.n_obs == 4
    assert w.label is WindowLabel.UNDERDETERMINED

    tau7 = np.linspace(0.0, 1.0, 7)
    u7 = _noisy(rng, 0.1 + 0.9 * np.exp(-3.0 * tau7))
    rivals = tuple(r for r in frontier_runes() if r != r_log_y)
    w7 = label_window(tau7, u7, r_log_y, 0.0, 1.0, noise=NOISE, neighbors=rivals)
    assert w7.label is WindowLabel.UNDERDETERMINED
    assert w7.reason == "rival-not-evaluable"


def test_step_jump_is_target_misfit() -> None:
    rng = np.random.default_rng(3)
    tau = np.linspace(0.0, 1.0, 20)
    u = _noisy(rng, np.where(tau < 0.5, 0.2, 1.0))
    w = label_window(
        tau,
        u,
        Rune("log", "plain", 1, False),
        0.0,
        1.0,
        noise=NOISE,
        neighbors=(Rune("plain", "plain", 1, False),),
    )
    assert w.label is WindowLabel.INVALID
    assert w.reason == "target-misfit"


def test_logit_and_power_fit_size_shape_split_with_replicates() -> None:
    rng = np.random.default_rng(4)
    t = np.linspace(0.0, 10.0, 8)
    x = t / 10.0
    base = 0.05 + 0.9 * (x**4.0) / (0.35**4.0 + x**4.0)
    y = np.column_stack([base + rng.normal(0, 0.01, t.size) for _ in range(3)])
    trace = build_trace(t, np.abs(y))
    tau, u = observations(trace)
    assert tau.size == 24

    fit = fit_rune(Rune("logit", "log", 1, False), tau, u, var_floor=1e-8)
    assert np.isfinite(fit.rss)
    assert fit.size_params.size == 2
    assert fit.shape_params.size == 3

    p_fit = fit_rune(Rune("log", "log", 1, False), tau, np.sqrt(0.05 + tau), var_floor=1e-8)
    assert np.isfinite(p_fit.rss)
    assert p_fit.rss < 1e-4
    assert p_fit.size_params.size == 2
    assert p_fit.shape_params.size == 2


def test_candidate_windows_respect_min_dots() -> None:
    tau = np.linspace(0.0, 1.0, 7)
    wins = candidate_windows(tau, min_dots=5)
    assert len(wins) == 6
    assert wins[0][0] == 0.0
    assert max(b for _, b in wins) == 1.0


def test_evidence_box_reaches_into_where_rival_deviates() -> None:
    from src.gen.labeler.evidence import evidence_box, expected_window

    tau_dense = np.linspace(0.0, 1.0, 200)
    u_true = 0.05 + 0.9 / (1.0 + np.exp(-14.0 * (tau_dense - 0.6)))
    dots = np.linspace(0.0, 1.0, 21)
    r_logit = Rune("logit", "plain", 1, False)
    best, _ = evidence_box(
        tau_dense, u_true, dots, r_logit, noise=0.01, neighbors=(Rune("plain", "plain", 1, False),)
    )
    assert best is not None
    assert best.tau_start < 0.6 < best.tau_end

    few = expected_window(
        tau_dense,
        u_true,
        dots,
        r_logit,
        0.4,
        0.62,
        noise=0.01,
        neighbors=(Rune("log", "plain", 2, False),),
    )
    assert few.n_obs == 5
    assert few.margin == float("-inf")


def test_nested_rival_win_is_underdetermined_not_invalid() -> None:
    """A simpler nested rival winning only rejects the target's extra params, not the target."""
    rich = Rune(YAxis.LOG, XAxis.PLAIN, 2, False)
    simple = Rune(YAxis.LOG, XAxis.PLAIN, 1, False)
    # simple is a special case of rich: its win cannot invalidate rich.
    assert verdict_from_margins(rich, {simple: -8.0}, 4.0) is WindowLabel.UNDERDETERMINED
    # A richer rival winning does reject the target.
    logit = Rune(YAxis.LOGIT, XAxis.PLAIN, 1, False)
    assert verdict_from_margins(simple, {logit: -8.0}, 4.0) is WindowLabel.INVALID
    # Non-nested rival winning also rejects the target.
    wave = Rune(YAxis.PLAIN, XAxis.PLAIN, 1, True)
    assert verdict_from_margins(simple, {wave: -8.0}, 4.0) is WindowLabel.INVALID
    # Within delta nothing is rejected.
    assert verdict_from_margins(rich, {simple: -2.0}, 4.0) is WindowLabel.UNDERDETERMINED


def test_worksheets_kinds_and_minimality() -> None:
    from src.gen.labeler.worksheets import WorksheetKind, worksheets_for_curve

    sheets = worksheets_for_curve(Rune("plain", "log", 1, False), seed=3)
    kinds = {w.kind for w in sheets}
    assert WorksheetKind.OTHER_RUNE in kinds
    by_kind = {w.kind: w for w in sheets}
    if WorksheetKind.EXACT in by_kind:
        exact = by_kind[WorksheetKind.EXACT]
        assert exact.label is WindowLabel.RUNE
        if WorksheetKind.NARROWER in by_kind:
            narrow = by_kind[WorksheetKind.NARROWER]
            assert narrow.tau_end - narrow.tau_start < exact.tau_end - exact.tau_start
            assert narrow.label is not WindowLabel.RUNE
    else:
        assert WorksheetKind.NON_SEPARABLE in kinds
    for w in sheets:
        if w.kind is WorksheetKind.FEATURELESS:
            assert w.label is not WindowLabel.RUNE
        d = w.to_dict()
        assert d["kind"] == w.kind.value and d["label"] == w.label.value
