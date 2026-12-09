"""Strict two-stage discovery pipeline: Stage I (Shape on Pulled-Taut String) & Stage II (Params).

- **Stage I (`stage1_read_shape`):** Dots -> Straight-Line Polyline -> Adaptive Cubic B-Spline
  -> Physical Tracer Ride (Rollercoaster + 2-axis Gondola) -> Pull String Taut (variable stroke
  width along normalized arc length ``s / L``) -> Compositional Runes & Shape Confidence Set.
  Completely independent of Stage II ODE parameter optimization.
- **Stage II (`stage2_fit_parameters`):** Pure, Retrofit-independent ODE parameter optimizer
  (log-space ``least_squares`` + SciPy ``Radau`` verification + ``AICc`` + sloppiness + Antimony
  + active next pin ``t*``) fitted strictly to raw measurements.
- **`discover`:** Thin orchestrator composing Stage I -> Stage II.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from lib.curve.builder import Curve, build_curve
from lib.objects.base import Object
from lib.objects.registry import default_objects
from lib.runes import read_string_shape
from lib.types import (
    BoxPrediction,
    CandidateFit,
    DiscoveryResult,
    Stage1Result,
    Stage2Result,
    TraceData,
)
from lib.verify.fitter import fit_and_verify_object
from lib.verify.metrics import compute_akaike_weights, compute_next_sample_t

if TYPE_CHECKING:
    from src.model.moe import ObjectMoE

_SAFETY_BASELINES = ("Linear", "Exponential")


def _is_adequate_fit(fit: CandidateFit) -> bool:
    """Return True when a candidate explains measurements within the OOD/noise bounds."""
    return not (fit.nrmse > 0.14 or (fit.chi2_nu > 5.0 and fit.nrmse > 0.08))


def _rank_candidates(items: list[CandidateFit]) -> tuple[CandidateFit, ...]:
    """Sort Stage-II candidates strictly by raw-measurement (AICc, RSS) and mark ΔAICc ≤ 2 ties."""
    ordered = sorted(items, key=lambda item: (item.aicc, item.rss))
    weights = compute_akaike_weights([item.aicc for item in ordered])
    min_aicc = ordered[0].aicc
    return tuple(
        replace(
            item,
            akaike_weight=float(w),
            indistinguishable=(
                idx > 0
                and math.isfinite(min_aicc)
                and math.isfinite(item.aicc)
                and (item.aicc - min_aicc) <= 2.0
            ),
        )
        for idx, (item, w) in enumerate(zip(ordered, weights, strict=True))
    )


def _rank_underdetermined(items: list[CandidateFit]) -> tuple[CandidateFit, ...]:
    """Rank Stage-II adequate models strictly by raw-measurement RSS when AICc is undefined.

    Assigns uniform nonzero weight across all pin-consistent contenders (every undefined-AICc fit
    plus every finite-AICc fit within ΔAICc ≤ 10 of the best finite fit) so next-sample selection
    ``t*`` places the next pin where contenders diverge most.
    """
    ordered = sorted(items, key=lambda item: item.rss)
    finite_aiccs = [item.aicc for item in ordered if math.isfinite(item.aicc)]
    min_finite = min(finite_aiccs) if finite_aiccs else float("inf")
    contender_mask = [
        (not math.isfinite(item.aicc)) or (item.aicc - min_finite <= 10.0) for item in ordered
    ]
    n_contenders = max(sum(contender_mask), 1)
    return tuple(
        replace(
            item,
            akaike_weight=(1.0 / n_contenders if is_contender else 0.0),
            indistinguishable=is_contender,
        )
        for item, is_contender in zip(ordered, contender_mask, strict=True)
    )


def _select_candidates(
    objects: Sequence[Object],
    ranked_names: Sequence[str] | None,
    top_k: int | None,
) -> list[Object]:
    by_name = {obj.name: obj for obj in objects}
    if ranked_names is None or top_k is None:
        return list(objects)

    chosen: list[Object] = []
    seen: set[str] = set()
    for name in ranked_names[:top_k]:
        if name in by_name and name not in seen:
            chosen.append(by_name[name])
            seen.add(name)
    for base_name in _SAFETY_BASELINES:
        if base_name in by_name and base_name not in seen:
            chosen.append(by_name[base_name])
            seen.add(base_name)
    return chosen


def stage1_read_shape(
    trace: TraceData,
    *,
    moe: "ObjectMoE | None" = None,
) -> Stage1Result:
    """Stage I (Retrofit): Dots -> Polyline -> Spline -> Ride -> Pull Taut -> Shape / Runes.

    Completely self-contained and independent of Stage-II ODE parameter optimization.
    """
    curve_obj = build_curve(trace)
    # From here on Stage I sees only the string. The Curve (with its dot overlay) is returned
    # for display and as Stage II's starting hint, never read by the shape reader.
    string = curve_obj.taut
    shape = read_string_shape(string)
    box_predictions: list[BoxPrediction] = []
    ranked_names: list[str] = list(shape.ranked_objects)

    if moe is not None:
        from src.model.features import extract_curve_features

        curve_ch, ctx = extract_curve_features(string)
        ranked_global = moe.predict_ranked(curve_ch, ctx)
        ranked_names = [name for name, _ in ranked_global]

        windows = string.ride.hot_windows() or ((0.0, 1.0),)
        for idx, (w0, w1) in enumerate(windows):
            w_curve, w_ctx = extract_curve_features(string, tau_start=w0, tau_end=w1)
            pred = moe.predict_verdict(w_curve, w_ctx)
            box_predictions.append(
                BoxPrediction(
                    window_index=idx,
                    tau_start=float(w0),
                    tau_end=float(w1),
                    top_object=pred.top_object,
                    probability=pred.ranked[0][1],
                    status=pred.status,
                )
            )
    else:
        for wr in shape.window_runes:
            box_predictions.append(
                BoxPrediction(
                    window_index=wr.window_index,
                    tau_start=wr.tau_start,
                    tau_end=wr.tau_end,
                    top_object=wr.object_name,
                    probability=wr.probability,
                    status="rune",
                )
            )

    return Stage1Result(
        status=shape.status,
        curve=curve_obj,
        string_shape=shape,
        box_predictions=tuple(box_predictions),
        ranked_objects=tuple(ranked_names),
        contenders=shape.contenders,
    )


def stage2_fit_parameters(
    trace: TraceData,
    objects: Sequence[Object] | None = None,
    *,
    curve: Curve | None = None,
    noise_std: float | None = None,
) -> Stage2Result:
    """Stage II (Retrofit-independent): pure ODE parameter optimization & Radau verification.

    Fits parameters strictly against raw measurements ``(trace.t, y_obs)``. ``curve`` is optional
    and used only as a starting-point hint ``theta0`` inside ``obj.build_ode(trace, curve)``.
    """
    catalog = tuple(objects) if objects is not None else default_objects()
    if not catalog:
        raise ValueError("objects catalog must be non-empty")

    fitted: list[CandidateFit] = []
    for obj in catalog:
        fit = fit_and_verify_object(obj, trace, curve, noise_std=noise_std)
        if fit is not None:
            fitted.append(fit)

    if not fitted:
        t_star, _ = compute_next_sample_t((), trace=trace)
        return Stage2Result(
            status="none_found",
            candidates=(),
            next_sample_t=t_star,
            next_sample_reason="No candidate ODE integrated cleanly",
        )

    adequate = [fit for fit in fitted if _is_adequate_fit(fit)]
    if not adequate:
        t_star, _ = compute_next_sample_t((), trace=trace)
        return Stage2Result(
            status="none_found",
            candidates=_rank_candidates(fitted),
            next_sample_t=t_star,
            next_sample_reason="No candidate matches measurements within noise floor",
        )

    finite_fits = [fit for fit in adequate if math.isfinite(fit.aicc)]
    undef_fits = [fit for fit in adequate if not math.isfinite(fit.aicc)]
    aicc_blocked = bool(undef_fits) and (
        not finite_fits
        or min(fit.rss for fit in undef_fits) < min(finite_fits, key=lambda f: f.aicc).rss
    )
    if aicc_blocked:
        ranked_fits = _rank_underdetermined(adequate)
        t_star, reason = compute_next_sample_t(ranked_fits, trace=trace)
        return Stage2Result(
            status="underdetermined",
            candidates=ranked_fits,
            next_sample_t=t_star,
            next_sample_reason=reason,
        )

    ranked_fits = _rank_candidates(adequate)
    t_star, reason = compute_next_sample_t(ranked_fits, trace=trace)
    return Stage2Result(
        status="ok",
        candidates=ranked_fits,
        next_sample_t=t_star,
        next_sample_reason=reason,
    )


def discover(
    trace: TraceData,
    *,
    objects: Sequence[Object] | None = None,
    moe: "ObjectMoE | None" = None,
    top_k: int | None = None,
    grid_size: int = 256,
    noise_std: float | None = None,
) -> DiscoveryResult:
    """Thin orchestrator composing strict Stage I (Shape) -> Stage II (Parameter Optimization)."""
    del grid_size  # Retained for API compatibility; Curve builds on canonical grids.
    catalog = tuple(objects) if objects is not None else default_objects()
    if not catalog:
        raise ValueError("objects catalog must be non-empty")

    s1 = stage1_read_shape(trace, moe=moe)
    shortlist = _select_candidates(catalog, s1.ranked_objects, top_k=top_k)
    s2 = stage2_fit_parameters(trace, shortlist, curve=s1.curve, noise_std=noise_std)

    return DiscoveryResult(
        status=s2.status,
        curve=s1.curve,
        box_predictions=s1.box_predictions,
        candidates=s2.candidates,
        next_sample_t=s2.next_sample_t,
        next_sample_reason=s2.next_sample_reason,
        string_shape=s1.string_shape,
    )
