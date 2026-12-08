"""End-to-end discovery pipeline connecting Curve geometry, ObjectMoE, and Radau verification."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from lib.curve.builder import build_curve
from lib.objects.base import Object
from lib.objects.registry import default_objects
from lib.runes import read_string_shape
from lib.types import (
    BoxPrediction,
    CandidateFit,
    DiscoveryResult,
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
    """Sort candidates by (AICc, string_nrmse, RSS), compute weights, and mark ties within Δ ≤ 2."""
    ordered = sorted(items, key=lambda item: (item.aicc, item.string_nrmse, item.rss))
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
    """Rank adequate models when too few pins leave AICc undefined for a richer contender.

    Orders by combined string + pin fidelity so the best shape match on the string is #1
    ("right until proven wrong"), while keeping every pin-consistent contender weighted so
    next-sample selection ``t*`` places the next pin where they diverge most.
    """
    ordered = sorted(
        items,
        key=lambda item: (
            0.5 * item.string_nrmse + 0.5 * item.nrmse + 0.005 * int(item.theta.size),
            item.rss,
        ),
    )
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


def discover(
    trace: TraceData,
    *,
    objects: Sequence[Object] | None = None,
    moe: "ObjectMoE | None" = None,
    top_k: int | None = None,
    grid_size: int = 256,
    noise_std: float | None = None,
) -> DiscoveryResult:
    """Two-stage string-first discovery: read Shape (Runes) on the string, fit ODE params later.

    1. Build the continuous cubic B-spline string (``build_curve``) from the sparse pins.
    2. Read the shape directly on the string across the 5 Savant Charts and compositional Runes
       (``read_string_shape``), plus optional ``ObjectMoE`` ranking on the 12 string/ride channels.
    3. Fit parameters for candidate ODE templates guided by the string and anchored by the pins,
       verify via SciPy ``Radau``, and suggest the next pin ``t*``.
    """
    del grid_size  # Retained for API compatibility; Curve builds on canonical grids.
    catalog = tuple(objects) if objects is not None else default_objects()
    if not catalog:
        raise ValueError("objects catalog must be non-empty")

    curve_obj = build_curve(trace)
    shape = read_string_shape(curve_obj)
    box_predictions: list[BoxPrediction] = []
    ranked_names: list[str] | None = list(shape.ranked_objects)

    if moe is not None:
        from src.model.features import extract_curve_features

        curve_ch, ctx = extract_curve_features(curve_obj)
        ranked_global = moe.predict_ranked(curve_ch, ctx)
        ranked_names = [name for name, _ in ranked_global]

        windows = curve_obj.ride.hot_windows() or ((0.0, 1.0),)
        for idx, (w0, w1) in enumerate(windows):
            w_curve, w_ctx = extract_curve_features(curve_obj, tau_start=w0, tau_end=w1)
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

    shortlist = _select_candidates(catalog, ranked_names, top_k=top_k)
    fitted: list[CandidateFit] = []
    for obj in shortlist:
        fit = fit_and_verify_object(obj, trace, curve_obj, noise_std=noise_std)
        if fit is not None:
            fitted.append(fit)

    if not fitted:
        t_star, _ = compute_next_sample_t((), trace=trace)
        return DiscoveryResult(
            status="none_found",
            curve=curve_obj,
            box_predictions=tuple(box_predictions),
            candidates=(),
            next_sample_t=t_star,
            next_sample_reason="No candidate ODE integrated cleanly",
            string_shape=shape,
        )

    adequate = [fit for fit in fitted if _is_adequate_fit(fit)]
    if not adequate:
        t_star, _ = compute_next_sample_t((), trace=trace)
        return DiscoveryResult(
            status="none_found",
            curve=curve_obj,
            box_predictions=tuple(box_predictions),
            candidates=_rank_candidates(fitted),
            next_sample_t=t_star,
            next_sample_reason="No candidate matches measurements within noise floor",
            string_shape=shape,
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
        return DiscoveryResult(
            status="underdetermined",
            curve=curve_obj,
            box_predictions=tuple(box_predictions),
            candidates=ranked_fits,
            next_sample_t=t_star,
            next_sample_reason=reason,
            string_shape=shape,
        )

    ranked_fits = _rank_candidates(adequate)
    t_star, reason = compute_next_sample_t(ranked_fits, trace=trace)
    return DiscoveryResult(
        status="ok",
        curve=curve_obj,
        box_predictions=tuple(box_predictions),
        candidates=ranked_fits,
        next_sample_t=t_star,
        next_sample_reason=reason,
        string_shape=shape,
    )
