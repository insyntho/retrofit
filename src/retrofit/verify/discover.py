"""End-to-end discovery pipeline connecting scanner, ObjectMoE, and Radau verification."""

from collections.abc import Sequence
from dataclasses import replace

from retrofit.ml.features import extract_window_features
from retrofit.ml.moe import REGIME_NAMES, ObjectMoE
from retrofit.objects.base import Object
from retrofit.objects.registry import default_objects
from retrofit.scanner.scan import scan_trace
from retrofit.types import (
    BoxPrediction,
    CandidateFit,
    DiscoveryResult,
    TraceData,
)
from retrofit.verify.fitter import fit_and_verify_object
from retrofit.verify.metrics import compute_akaike_weights, compute_next_sample_t

_SAFETY_BASELINES = ("Linear", "Exponential")


def _select_candidates(
    objects: Sequence[Object],
    ranked_names: Sequence[str] | None,
    top_k: int,
) -> list[Object]:
    by_name = {obj.name: obj for obj in objects}
    if ranked_names is None:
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
    moe: ObjectMoE | None = None,
    top_k: int = 5,
    grid_size: int = 256,
    noise_std: float | None = None,
) -> DiscoveryResult:
    """Run smooth trajectory scan, MoE proposal, Radau ODE fitting, and AICc ranking."""
    catalog = tuple(objects) if objects is not None else default_objects()
    if not catalog:
        raise ValueError("objects catalog must be non-empty")

    scan = scan_trace(trace, grid_size=grid_size, noise_std=noise_std)
    regime_weights = {name: 0.0 for name in REGIME_NAMES}
    box_predictions: list[BoxPrediction] = []
    ranked_names: list[str] | None = None

    if moe is not None:
        curve, ctx = extract_window_features(scan)
        ranked_global, regime_weights = moe.predict_ranked(curve, ctx)
        ranked_names = [name for name, _ in ranked_global]

        for alpha in scan.alphas:
            a_curve, a_ctx = extract_window_features(
                scan, tau_start=alpha.tau_start, tau_end=alpha.tau_end
            )
            a_ranked, a_regimes = moe.predict_ranked(a_curve, a_ctx)
            top_obj, top_prob = a_ranked[0]
            top_regime = max(a_regimes.items(), key=lambda kv: kv[1])[0]
            box_predictions.append(
                BoxPrediction(
                    alpha_index=alpha.index,
                    top_object=top_obj,
                    probability=top_prob,
                    regime=top_regime,
                )
            )

    shortlist = _select_candidates(catalog, ranked_names, top_k=top_k)
    fitted: list[CandidateFit] = []
    for obj in shortlist:
        fit = fit_and_verify_object(obj, trace, scan)
        if fit is not None:
            fitted.append(fit)

    if not fitted:
        return DiscoveryResult(
            status="none_found",
            scan=scan,
            box_predictions=tuple(box_predictions),
            regime_weights=regime_weights,
            candidates=(),
            next_sample_t=None,
            next_sample_reason="No candidate ODE integrated cleanly",
        )

    fitted.sort(key=lambda item: item.aicc)
    weights = compute_akaike_weights([item.aicc for item in fitted])
    min_aicc = fitted[0].aicc
    ranked_fits = tuple(
        replace(
            item,
            akaike_weight=float(w),
            indistinguishable=(idx > 0 and (item.aicc - min_aicc) <= 2.0),
        )
        for idx, (item, w) in enumerate(zip(fitted, weights, strict=True))
    )

    best = ranked_fits[0]
    ood = best.nrmse > 0.14 or (best.chi2_nu > 5.0 and best.nrmse > 0.08)
    if ood:
        return DiscoveryResult(
            status="none_found",
            scan=scan,
            box_predictions=tuple(box_predictions),
            regime_weights=regime_weights,
            candidates=ranked_fits,
            next_sample_t=None,
            next_sample_reason="No candidate matches measurements within noise floor",
        )

    t_star, reason = compute_next_sample_t(ranked_fits)
    return DiscoveryResult(
        status="ok",
        scan=scan,
        box_predictions=tuple(box_predictions),
        regime_weights=regime_weights,
        candidates=ranked_fits,
        next_sample_t=t_star,
        next_sample_reason=reason,
    )
