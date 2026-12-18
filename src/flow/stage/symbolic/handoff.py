"""Read-only Stage I symbolic handoff contract (zero fitted numerical parameters)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.gauge import GaugeSlice
from lib.object_field import AnalogObject
from lib.saliency import SaliencyReport
from src.flow.stage.symbolic.infer import InferenceResult
from src.flow.stage.symbolic.plan import GeometricPlan
from src.flow.stage.symbolic.verify_algebra import VerifiedSymbolic


def _sanitize_tokens_per_regime(member: dict[str, Any]) -> list[list[int]]:
    tpr = member.get("tokens_per_regime")
    if tpr is not None:
        return [[int(tok) for tok in seg] for seg in tpr]
    raw = member.get("tokens", ())
    if raw and isinstance(raw[0], (tuple, list)):
        return [[int(tok) for tok in seg] for seg in raw]
    return [[int(tok) for tok in raw]]


def _sanitize_member(member: dict[str, Any]) -> dict[str, Any]:
    """Serialize one Stage I symbolic candidate with strictly zero fitted parameters."""
    tpr = _sanitize_tokens_per_regime(member)
    return {
        "tokens_per_regime": tpr,
        "tree": str(member["tree"]),
        "skeleton": str(member["skeleton"]),
        "ode_skeleton": member["ode_skeleton"],
        "autonomy": str(member["autonomy"]),
        "asymptotic_class": str(member["asymptotic_class"]),
        "param_count": int(member["param_count"]),
        "min_dots": int(member["min_dots"]),
        "score": float(member["score"]),
        "weak_form_family": member.get("weak_form_family"),
        "weak_form_residual": (
            float(member["weak_form_residual"])
            if member.get("weak_form_residual") is not None
            else None
        ),
        "weak_form_delta_tube": (
            float(member["weak_form_delta_tube"])
            if member.get("weak_form_delta_tube") is not None
            else None
        ),
        "weak_form_subtag": member.get("weak_form_subtag"),
        "underdetermined": bool(member.get("underdetermined", False)),
        "warnings": [str(w) for w in member.get("warnings", ())],
        "is_switched": bool(member.get("is_switched", False)),
        "kink_taus": [float(k) for k in member.get("kink_taus", ())],
        "intervals": [[float(a), float(b)] for a, b in member.get("intervals", ((0.0, 1.0),))],
        "equivalence_class_rank": int(member.get("equivalence_class_rank", 0)),
    }


@dataclass(frozen=True)
class SymbolicEstimate:
    """Strict read-only Stage I symbolic estimate passed to Stage II and reporting.

    Contains pure symbolic structures (skeletons, trees, ODE skeletons, autonomy
    tags, equivalence classes, switch regimes, flatness/outlier flags, and the
    fitter-free geometric next-sample plan) with ZERO fitted numerical parameters.
    """

    name: str
    columns: tuple[str, str]
    n_raw: int
    n_total: int
    origin_anchored: bool
    t_max: float
    y_max: float
    is_flat_null: bool
    best_null: str | None
    nfa_line: float
    nfa_exp: float
    nfa_pow: float
    is_switched: bool
    kink_taus: tuple[float, ...]
    kink_times: tuple[float, ...]
    regimes: tuple[tuple[float, float], ...]
    outlier_indices: tuple[int, ...]
    has_certified_extremum: bool
    extrapolation_bifurcation: bool
    bifurcation_explanation: str
    inference_source: str
    checkpoint_used: str | None
    autonomy_probs: dict[str, float] | None
    equivalence_classes: tuple[dict[str, Any], ...]
    top_candidates: tuple[dict[str, Any], ...]
    plan: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serializable representation of the Stage I handoff."""
        return {
            "stage": "stage1_symbolic",
            "name": self.name,
            "columns": list(self.columns),
            "n_raw": self.n_raw,
            "n_total": self.n_total,
            "origin_anchored": self.origin_anchored,
            "t_max": self.t_max,
            "y_max": self.y_max,
            "saliency": {
                "is_flat_null": self.is_flat_null,
                "best_null": self.best_null,
                "nfa_line": self.nfa_line,
                "nfa_exp": self.nfa_exp,
                "nfa_pow": self.nfa_pow,
                "is_switched": self.is_switched,
                "kink_taus": list(self.kink_taus),
                "kink_times": list(self.kink_times),
                "regimes": [list(interval) for interval in self.regimes],
                "outlier_indices": list(self.outlier_indices),
            },
            "algebraic_verification": {
                "has_certified_extremum": self.has_certified_extremum,
                "extrapolation_bifurcation": self.extrapolation_bifurcation,
                "bifurcation_explanation": self.bifurcation_explanation,
            },
            "inference": {
                "source": self.inference_source,
                "checkpoint_used": self.checkpoint_used,
                "autonomy_probs": self.autonomy_probs,
            },
            "equivalence_classes": list(self.equivalence_classes),
            "top_candidates": list(self.top_candidates),
            "plan": self.plan,
        }

    def save_json(self, path: str | Path) -> Path:
        """Write ``handoff.json`` to disk with clean UTF-8 formatting."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out_path


def build_handoff(
    gauge: GaugeSlice,
    obj: AnalogObject,
    saliency: SaliencyReport,
    inference: InferenceResult,
    verified: VerifiedSymbolic,
    plan: GeometricPlan,
) -> SymbolicEstimate:
    """Assemble the read-only Stage I ``SymbolicEstimate`` handoff artifact."""
    _ = obj  # Object mesh is never leaked into the symbolic handoff.

    eq_classes: list[dict[str, Any]] = []
    for eq_cls in verified.equivalence_classes:
        rank = int(eq_cls["rank"])
        members = []
        for m in eq_cls["members"]:
            m_copy = dict(m)
            m_copy["equivalence_class_rank"] = rank
            members.append(_sanitize_member(m_copy))
        eq_classes.append(
            {
                "rank": rank,
                "underdetermined": bool(eq_cls["underdetermined"]),
                "min_param_count": int(eq_cls["min_param_count"]),
                "max_param_count": int(eq_cls["max_param_count"]),
                "asymptotic_classes": [str(a) for a in eq_cls["asymptotic_classes"]],
                "members": members,
            }
        )

    top_candidates = tuple(_sanitize_member(m) for m in verified.top_candidates)
    kink_taus = tuple(float(k) for k in verified.kink_taus)
    kink_times = tuple(float(gauge.to_t(k)) for k in kink_taus)

    first_regime = inference.regimes[0] if inference.regimes else None
    inference_source = first_regime.source if first_regime is not None else "algebraic_fallback"
    autonomy_probs = (
        dict(first_regime.autonomy_probs)
        if first_regime is not None and first_regime.autonomy_probs is not None
        else None
    )

    plan_dict: dict[str, Any] = {
        "t_next_candidates": [
            {
                "t": float(c["t"]),
                "tau": float(c["tau"]),
                "score": float(c["score"]),
                "sigma": float(c["sigma"]),
                "qbc_spread": float(c["qbc_spread"]),
                "reason": str(c["reason"]),
            }
            for c in plan.t_next_candidates
        ],
        "nyquist_warnings": [
            {
                "tau_lo": float(w["tau_lo"]),
                "tau_hi": float(w["tau_hi"]),
                "t_lo": float(w["t_lo"]),
                "t_hi": float(w["t_hi"]),
                "gap_fraction": float(w["gap_fraction"]),
                "message": str(w["message"]),
            }
            for w in plan.nyquist_warnings
        ],
        "n_prony": int(plan.n_prony),
        "n_geom": int(plan.n_geom),
        "est_extra_n": int(plan.est_extra_n),
        "suggest_horizon_extension": bool(plan.suggest_horizon_extension),
        "t_horizon": float(plan.t_horizon) if plan.t_horizon is not None else None,
        "horizon_reason": str(plan.horizon_reason),
        "charts_used": list(plan.charts_used),
    }

    return SymbolicEstimate(
        name=gauge.name,
        columns=gauge.columns,
        n_raw=gauge.n_raw,
        n_total=gauge.n_total,
        origin_anchored=gauge.origin_anchored,
        t_max=gauge.t_max,
        y_max=gauge.y_max,
        is_flat_null=saliency.is_flat_null,
        best_null=saliency.best_null,
        nfa_line=float(saliency.nfa_line),
        nfa_exp=float(saliency.nfa_exp),
        nfa_pow=float(saliency.nfa_pow),
        is_switched=verified.is_switched,
        kink_taus=kink_taus,
        kink_times=kink_times,
        regimes=tuple((float(a), float(b)) for a, b in saliency.regimes),
        outlier_indices=tuple(int(i) for i in saliency.outlier_indices),
        has_certified_extremum=verified.has_certified_extremum,
        extrapolation_bifurcation=verified.extrapolation_bifurcation,
        bifurcation_explanation=verified.bifurcation_explanation,
        inference_source=inference_source,
        checkpoint_used=inference.checkpoint_used,
        autonomy_probs=autonomy_probs,
        equivalence_classes=tuple(eq_classes),
        top_candidates=top_candidates,
        plan=plan_dict,
    )
