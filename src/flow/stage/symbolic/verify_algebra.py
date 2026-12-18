"""Stage I algebraic verification, obstruction theorems, and switched regime composition."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from lib.grammar import combine_regimes, describe_ast
from lib.object_field import AnalogObject
from lib.saliency import SaliencyReport
from lib.weak_form import (
    FamilyVerdict,
    evaluate_weak_forms,
    has_certified_extremum,
    verify_and_group_candidates,
)
from src.flow.stage.symbolic.infer import InferenceResult
from src.flow.stage.symbolic.object import build_segment_object, ensure_object_compat


@dataclass
class VerifiedSymbolic:
    """Stage I weak-form verified equivalence classes and structural diagnostics."""

    equivalence_classes: list[dict[str, Any]]
    top_candidates: list[dict[str, Any]]
    verdicts: dict[str, FamilyVerdict]
    has_certified_extremum: bool
    extrapolation_bifurcation: bool
    bifurcation_explanation: str
    is_switched: bool
    kink_taus: tuple[float, ...]
    regimes: list[dict[str, Any]]


def _group_switched_survivors(survivors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster combined piecewise (⧺) skeletons into ranked equivalence classes."""
    if not survivors:
        return []

    ordered = sorted(
        survivors,
        key=lambda item: (
            item["underdetermined"],
            item["param_count"],
            -item["score"],
            item["weak_form_residual"] if item["weak_form_residual"] is not None else 1.0,
        ),
    )

    classes: list[dict[str, Any]] = []
    remaining = list(ordered)
    while remaining:
        anchor = remaining.pop(0)
        anchor_underdet = anchor["underdetermined"]
        anchor_p = anchor["param_count"]
        max_p = anchor_p + 1

        group = [anchor]
        leftover: list[dict[str, Any]] = []
        for cand in remaining:
            if cand["underdetermined"] == anchor_underdet and cand["param_count"] <= max_p:
                group.append(cand)
            else:
                leftover.append(cand)

        group.sort(
            key=lambda item: (
                -item["score"],
                item["param_count"],
                item["weak_form_residual"] if item["weak_form_residual"] is not None else 1.0,
            )
        )
        asymptotic_classes = sorted({m["asymptotic_class"] for m in group})
        classes.append(
            {
                "rank": len(classes),
                "underdetermined": anchor_underdet,
                "min_param_count": min(m["param_count"] for m in group),
                "max_param_count": max(m["param_count"] for m in group),
                "asymptotic_classes": asymptotic_classes,
                "members": group,
            }
        )
        remaining = leftover
    return classes


def _flatten_top_candidates(
    equivalence_classes: list[dict[str, Any]],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Extract an ordered flat candidate list from ranked equivalence classes."""
    flat: list[dict[str, Any]] = []
    for eq_cls in equivalence_classes:
        rank = int(eq_cls["rank"])
        for member in eq_cls["members"]:
            entry = dict(member)
            entry["equivalence_class_rank"] = rank
            flat.append(entry)
            if len(flat) >= limit and rank > 0:
                return flat
    return flat


def _extract_regime_top_members(
    reg_res: dict[str, Any],
    fallback_candidates: list[tuple[tuple[int, ...], float]],
    max_per_regime: int,
) -> list[dict[str, Any]]:
    members: list[dict[str, Any]] = []
    for eq_cls in reg_res["equivalence_classes"]:
        for m in eq_cls["members"]:
            members.append(m)
            if len(members) >= max_per_regime:
                return members
    if members:
        return members

    # Graceful fallback if every candidate on a tiny sub-segment failed weak forms.
    for tokens, score in fallback_candidates[: min(2, max_per_regime)]:
        spec = describe_ast(tokens)
        members.append(
            {
                "tokens": spec.tokens,
                "tree": spec.tree,
                "skeleton": spec.skeleton,
                "ode_skeleton": spec.ode_skeleton,
                "autonomy": spec.autonomy,
                "asymptotic_class": spec.asymptotic_class,
                "score": float(score),
                "param_count": spec.param_count,
                "min_dots": spec.min_dots,
                "weak_form_family": spec.weak_form_family,
                "weak_form_residual": None,
                "weak_form_delta_tube": None,
                "weak_form_subtag": None,
                "underdetermined": True,
                "warnings": [
                    "No weak-form survivor on sub-regime; retained top inference candidate"
                ],
            }
        )
    return members


def verify_symbolic(
    obj: AnalogObject,
    saliency: SaliencyReport,
    inference: InferenceResult,
) -> VerifiedSymbolic:
    """Verify Stage I candidates via Weyl weak forms and Theorems 4.1, 4.3, and 4.4."""
    obj = ensure_object_compat(obj)
    kink_taus = tuple(float(k) for k in saliency.kink_taus)
    is_switched = len(saliency.regimes) > 1 and len(kink_taus) > 0

    if not is_switched:
        reg_pred = inference.regimes[0]
        res = verify_and_group_candidates(reg_pred.candidates, obj, is_switched=False)

        eq_classes: list[dict[str, Any]] = []
        for eq_cls in res["equivalence_classes"]:
            annotated_members = []
            for m in eq_cls["members"]:
                item = dict(m)
                item["tokens_per_regime"] = (tuple(m["tokens"]),)
                item["kink_taus"] = ()
                item["intervals"] = ((0.0, 1.0),)
                item["is_switched"] = False
                annotated_members.append(item)
            cls_copy = dict(eq_cls)
            cls_copy["members"] = annotated_members
            eq_classes.append(cls_copy)

        top_candidates = _flatten_top_candidates(eq_classes)
        return VerifiedSymbolic(
            equivalence_classes=eq_classes,
            top_candidates=top_candidates,
            verdicts=res["verdicts"],
            has_certified_extremum=bool(res["has_certified_extremum"]),
            extrapolation_bifurcation=bool(res["extrapolation_bifurcation"]),
            bifurcation_explanation=str(res["bifurcation_explanation"]),
            is_switched=False,
            kink_taus=(),
            regimes=[{"interval": (0.0, 1.0), **res}],
        )

    # Multi-regime C^0 switched path (Theorem 4.4): verify each smooth segment independently.
    global_verdicts = evaluate_weak_forms(obj)
    global_extremum = has_certified_extremum(obj)

    regime_results: list[dict[str, Any]] = []
    per_regime_pools: list[list[dict[str, Any]]] = []
    max_per_regime = 4 if len(inference.regimes) == 2 else 3

    for reg_pred in inference.regimes:
        tau_lo, tau_hi = reg_pred.interval
        seg_obj = build_segment_object(obj.gauge, tau_lo, tau_hi, m=obj.m, global_obj=obj)
        reg_res = verify_and_group_candidates(reg_pred.candidates, seg_obj, is_switched=False)
        regime_results.append({"interval": (tau_lo, tau_hi), **reg_res})
        per_regime_pools.append(
            _extract_regime_top_members(reg_res, reg_pred.candidates, max_per_regime)
        )

    combined_survivors: list[dict[str, Any]] = []
    n_dots_total = int(obj.gauge.n_total)

    for combo in product(*per_regime_pools):
        specs = [describe_ast(m["tokens"]) for m in combo]
        merged = combine_regimes(specs, kink_taus)
        scores = [max(float(m["score"]), 1e-6) for m in combo]
        combo_score = float(np.exp(np.mean(np.log(scores))))

        residuals = [
            float(m["weak_form_residual"])
            for m in combo
            if m.get("weak_form_residual") is not None
        ]
        deltas = [
            float(m["weak_form_delta_tube"])
            for m in combo
            if m.get("weak_form_delta_tube") is not None
        ]
        warnings: list[str] = []
        for idx_r, m in enumerate(combo):
            for w in m.get("warnings", ()):
                warnings.append(f"regime[{idx_r}]: {w}")

        underdet = any(bool(m.get("underdetermined", False)) for m in combo) or (
            n_dots_total < int(merged["min_dots"])
        )
        if n_dots_total < int(merged["min_dots"]):
            warnings.append(
                f"Theorem 4.3 (underdetermined): n_dots={n_dots_total} < "
                f"min_dots={merged['min_dots']}"
            )

        combined_survivors.append(
            {
                "tokens": tuple(tuple(m["tokens"]) for m in combo),
                "tokens_per_regime": tuple(tuple(m["tokens"]) for m in combo),
                "tree": merged["tree"],
                "skeleton": merged["skeleton"],
                "ode_skeleton": merged["ode_skeleton"],
                "autonomy": merged["autonomy"],
                "asymptotic_class": merged["asymptotic_class"],
                "score": combo_score,
                "param_count": int(merged["param_count"]),
                "min_dots": int(merged["min_dots"]),
                "weak_form_family": None,
                "weak_form_residual": float(np.mean(residuals)) if residuals else None,
                "weak_form_delta_tube": float(np.mean(deltas)) if deltas else None,
                "weak_form_subtag": "switched",
                "underdetermined": underdet,
                "warnings": warnings,
                "kink_taus": kink_taus,
                "intervals": merged["intervals"],
                "is_switched": True,
            }
        )

    eq_classes = _group_switched_survivors(combined_survivors)
    extrapolation_bifurcation = False
    bifurcation_explanation = "No surviving switched candidates."
    if eq_classes:
        top_cls = eq_classes[0]
        asym = list(top_cls["asymptotic_classes"])
        if len(asym) > 1:
            extrapolation_bifurcation = True
            summary = ", ".join(
                f"{m['tree']} ({m['asymptotic_class']})" for m in top_cls["members"]
            )
            bifurcation_explanation = (
                "Extrapolative bifurcation detected in final switched regime: top equivalence "
                f"class spans distinct large-t asymptotics {asym}: {summary}."
            )
        else:
            bifurcation_explanation = (
                f"No extrapolative bifurcation: top switched equivalence class agrees on "
                f"terminal asymptotic class '{asym[0]}'."
            )

    top_candidates = _flatten_top_candidates(eq_classes)
    return VerifiedSymbolic(
        equivalence_classes=eq_classes,
        top_candidates=top_candidates,
        verdicts=global_verdicts,
        has_certified_extremum=global_extremum,
        extrapolation_bifurcation=extrapolation_bifurcation,
        bifurcation_explanation=bifurcation_explanation,
        is_switched=True,
        kink_taus=kink_taus,
        regimes=regime_results,
    )
