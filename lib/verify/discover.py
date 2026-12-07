"""End-to-end discovery pipeline connecting Curve geometry, ObjectMoE, and Radau verification."""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from lib.curve.builder import build_curve
from lib.objects.base import Object
from lib.objects.registry import default_objects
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
    """Sort candidates by (AICc, RSS), compute Akaike weights, and mark ties within ΔAICc ≤ 2."""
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
    """Rank adequate models when AICc is undefined for a better-fitting higher-param contender.

    Assigns uniform nonzero weight across the plausible contenders (every undefined-AICc fit plus
    every finite-AICc fit within ΔAICc ≤ 10 of the best finite fit) so none is zeroed out and
    next-sample selection compares all of them.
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


def discover(
    trace: TraceData,
    *,
    objects: Sequence[Object] | None = None,
    moe: "ObjectMoE | None" = None,
    top_k: int | None = None,
    grid_size: int = 256,
    noise_std: float | None = None,
) -> DiscoveryResult:
    """Build Curve geometry, run optional MoE proposal, fit ODEs via Radau, and rank by AICc.

    By default (``top_k=None``), all objects in ``catalog`` are fitted on a single curve so the
    true mechanism cannot be dropped by an imperfect MoE shortlist; pass an explicit ``top_k``
    only when pruning a large catalog for speed.
    """
    del grid_size  # Retained for API compatibility; Curve builds on canonical grids.
    catalog = tuple(objects) if objects is not None else default_objects()
    if not catalog:
        raise ValueError("objects catalog must be non-empty")

    curve_obj = build_curve(trace)
    box_predictions: list[BoxPrediction] = []
    ranked_names: list[str] | None = None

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
        )

    finite_fits = [fit for fit in adequate if math.isfinite(fit.aicc)]
    undef_fits = [fit for fit in adequate if not math.isfinite(fit.aicc)]
    # When too few observations leave AICc undefined for an adequate model that fits strictly
    # better than the best finite-AICc model (or when no model has finite AICc), AICc cannot
    # settle parsimony vs. fit: return underdetermined, keep both weighted, and suggest t*.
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
    )
