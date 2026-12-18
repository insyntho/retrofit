"""Stage I symbolic AST inference (Helium ML beam search with algebraic fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from lib.grammar import (
    ATOM_TOKENS,
    AUTONOMY_CLASSES,
    ENV_EXP,
    ENV_GAUSS,
    ENV_POW,
    EXP,
    GAUSS,
    HILL,
    LINE,
    LOG,
    LOGISTIC,
    LOGNORM,
    LOGWAVE,
    OP_ADD2,
    OP_ADD3,
    OP_ADD_OSC,
    OP_ATOM,
    OP_MUL_OSC,
    POW,
    WAVE,
    canonicalize_tokens,
    describe_ast,
)
from lib.logsig import chunked_logsig_d3, object_path
from lib.object_field import AnalogObject
from lib.saliency import SaliencyReport
from lib.weak_form import evaluate_weak_forms, has_certified_extremum
from src.flow.stage.symbolic.object import build_segment_object, ensure_object_compat

DEFAULT_CHECKPOINT_CANDIDATES: tuple[Path, ...] = (
    Path("models/helium_max.pt"),
    Path("models/helium_standard.pt"),
    Path("models/helium_fast.pt"),
    Path("models/helium_latest.pt"),
)
DEFAULT_CHECKPOINT_REL: Path = Path("models/helium_standard.pt")
_REPO_ROOT: Path = Path(__file__).resolve().parents[4]

# Compact deterministic candidate pool used when no trained Helium weights exist yet.
_ALGEBRAIC_FALLBACK_POOL: tuple[tuple[int, ...], ...] = (
    *((OP_ATOM, atom) for atom in ATOM_TOKENS),
    (OP_ADD2, LINE, LOG),
    (OP_ADD2, LINE, EXP),
    (OP_ADD2, LINE, LOGISTIC),
    (OP_ADD2, LINE, HILL),
    (OP_ADD2, LINE, GAUSS),
    (OP_ADD2, LINE, WAVE),
    (OP_ADD2, EXP, EXP),
    (OP_ADD2, EXP, LOGISTIC),
    (OP_ADD2, EXP, GAUSS),
    (OP_ADD2, EXP, WAVE),
    (OP_ADD2, GAUSS, GAUSS),
    (OP_ADD2, WAVE, WAVE),
    (OP_MUL_OSC, ENV_EXP, WAVE),
    (OP_MUL_OSC, ENV_POW, LOGWAVE),
    (OP_MUL_OSC, ENV_GAUSS, WAVE),
    (OP_ADD_OSC, LINE, ENV_EXP, WAVE),
    (OP_ADD_OSC, EXP, ENV_EXP, WAVE),
    (OP_ADD3, LINE, EXP, EXP),
    (OP_ADD3, EXP, EXP, EXP),
)


@dataclass
class RegimePrediction:
    """Stage I symbolic beam candidates for a single smooth regime interval."""

    interval: tuple[float, float]
    candidates: list[tuple[tuple[int, ...], float]]
    source: str
    autonomy_probs: dict[str, float] | None


@dataclass
class InferenceResult:
    """Stage I symbolic inference output across all smooth regimes."""

    regimes: list[RegimePrediction]
    kink_taus: tuple[float, ...]
    checkpoint_used: str | None


def _resolve_checkpoint(checkpoint: str | Path | None) -> Path | None:
    if checkpoint is not None:
        p = Path(checkpoint)
        if p.exists():
            return p.resolve()
        alt = _REPO_ROOT / p
        if alt.exists():
            return alt.resolve()
        raise FileNotFoundError(f"Helium checkpoint not found: {checkpoint}")

    for rel in DEFAULT_CHECKPOINT_CANDIDATES:
        for candidate in (rel, _REPO_ROOT / rel):
            if candidate.exists():
                return candidate.resolve()
    return None


@lru_cache(maxsize=4)
def _load_helium_model(checkpoint_path: str) -> tuple[Any, dict[str, Any]]:
    from src.model.helium.net import HeliumModel

    model, meta = HeliumModel.load_checkpoint(checkpoint_path, device="cpu")
    return model, meta


def _predict_ml_regime(
    seg_obj: AnalogObject,
    ckpt_path: Path,
    beam_size: int,
) -> tuple[list[tuple[tuple[int, ...], float]], dict[str, float]]:
    import torch

    seg_obj = ensure_object_compat(seg_obj)
    model, _ = _load_helium_model(str(ckpt_path))

    chunk_ls, global_ls = chunked_logsig_d3(object_path(seg_obj), n_chunks=32)
    noise_est = float(getattr(seg_obj, "noise_est", seg_obj.sigma_eps))
    b_feats = np.array(
        [
            float(seg_obj.gauge.origin_anchored),
            float(seg_obj.f[0]),
            float(seg_obj.f[-1]),
            noise_est,
        ],
        dtype=np.float32,
    )

    chunk_t = torch.from_numpy(chunk_ls.astype(np.float32)).unsqueeze(0)
    global_t = torch.from_numpy(global_ls.astype(np.float32)).unsqueeze(0)
    bfeat_t = torch.from_numpy(b_feats).unsqueeze(0)

    out = model.predict_beam(chunk_t, global_t, bfeat_t, beam_size=beam_size)
    raw_beams = out["beams"][0]

    dedup: dict[tuple[int, ...], float] = {}
    for tokens, score in raw_beams:
        try:
            canon = canonicalize_tokens(tokens)
        except ValueError:
            continue
        sc = float(score)
        if canon not in dedup or sc > dedup[canon]:
            dedup[canon] = sc

    candidates = sorted(dedup.items(), key=lambda kv: -kv[1])[:beam_size]
    aut_probs_raw = out["autonomy_probs"][0].detach().cpu().tolist()
    autonomy_probs = {
        cls_name: float(prob)
        for cls_name, prob in zip(AUTONOMY_CLASSES, aut_probs_raw, strict=True)
    }
    return candidates, autonomy_probs


def _predict_algebraic_fallback_regime(
    seg_obj: AnalogObject,
    beam_size: int,
    *,
    is_flat_null: bool = False,
    best_null: str | None = None,
) -> list[tuple[tuple[int, ...], float]]:
    """Purely algebraic parameter-free candidate ranking using weak-form residuals."""
    seg_obj = ensure_object_compat(seg_obj)
    verdicts = evaluate_weak_forms(seg_obj)
    extremum = has_certified_extremum(seg_obj)

    scored: dict[tuple[int, ...], float] = {}
    for tokens in _ALGEBRAIC_FALLBACK_POOL:
        spec = describe_ast(tokens)
        parsimony = max(0.35, 1.0 - 0.06 * max(spec.param_count - 2, 0))

        if spec.weak_form_family is not None:
            v = verdicts[spec.weak_form_family]
            denom = max(v.delta_tube, 0.05)
            score = math.exp(-v.residual / denom) * parsimony

            # Discriminate ode_2nd subtags cleanly between biexp, damped wave, and pure wave.
            if v.family == "ode_2nd":
                if tokens == (OP_ADD2, EXP, EXP):
                    if v.subtag == "biexp":
                        score *= 1.08
                    elif v.subtag == "oscillatory":
                        score *= 0.10
                elif tokens == (OP_MUL_OSC, ENV_EXP, WAVE):
                    if v.subtag == "oscillatory":
                        score *= 1.08
                    elif v.subtag == "biexp":
                        score *= 0.10
                elif tokens == (OP_ATOM, WAVE):
                    lw = verdicts["line+wave"]
                    if not lw.compatible:
                        score *= 0.15
                    else:
                        score *= math.exp(-0.5 * lw.residual / max(lw.delta_tube, 0.05))
        else:
            # Families without a small linear annihilator receive a neutral structural prior.
            base = 0.35
            if tokens == (OP_ATOM, LOGNORM) and extremum:
                gamma_v = verdicts["gamma"]
                gauss_v = verdicts["gauss"]
                best_pulse_res = min(gamma_v.residual, gauss_v.residual)
                best_pulse_dt = max(gamma_v.delta_tube, gauss_v.delta_tube, 0.05)
                base = 0.72 * math.exp(-best_pulse_res / best_pulse_dt)
            score = base * parsimony

        # Theorem 4.1 prioritization: de-emphasize strictly monotone atoms when extremum exists.
        if extremum and spec.must_be_monotone:
            score *= 0.20

        scored[tokens] = float(score)

    if best_null == "exp":
        scored[(OP_ATOM, EXP)] = max(scored.get((OP_ATOM, EXP), 0.0), 0.98)
    elif best_null == "pow":
        scored[(OP_ATOM, POW)] = max(scored.get((OP_ATOM, POW), 0.0), 0.98)
    elif best_null == "line" or is_flat_null:
        scored[(OP_ATOM, LINE)] = max(scored.get((OP_ATOM, LINE), 0.0), 1.0)

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], describe_ast(kv[0]).param_count))
    return ranked[: max(beam_size, 1)]


def _ensure_flat_null_line_top(
    candidates: list[tuple[tuple[int, ...], float]],
    beam_size: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Guarantee ``(OP_ATOM, LINE)`` appears first when ``saliency.is_flat_null`` holds."""
    line_tok = (OP_ATOM, LINE)
    top_score = max((sc for _, sc in candidates), default=0.95)
    line_score = max(top_score, 0.99)
    rest = [(tok, sc) for tok, sc in candidates if tok != line_tok]
    merged = [(line_tok, line_score), *rest]
    return merged[: max(beam_size, 1)]


def infer_symbolic(
    obj: AnalogObject,
    saliency: SaliencyReport,
    *,
    checkpoint: str | Path | None = None,
    beam_size: int = 12,
) -> InferenceResult:
    """Infer Stage I symbolic AST beams for each smooth regime in ``saliency.regimes``.

    Uses ``HeliumModel`` when a trained checkpoint is supplied or
    ``models/helium_latest.pt`` exists; otherwise falls back cleanly to a
    deterministic parameter-free algebraic weak-form candidate pool.
    """
    obj = ensure_object_compat(obj)
    ckpt_path = _resolve_checkpoint(checkpoint)
    regimes = saliency.regimes or ((0.0, 1.0),)
    single_regime = len(regimes) == 1

    predictions: list[RegimePrediction] = []
    for tau_lo, tau_hi in regimes:
        if single_regime:
            seg_obj = obj
        else:
            seg_obj = build_segment_object(obj.gauge, tau_lo, tau_hi, m=obj.m, global_obj=obj)

        if ckpt_path is not None:
            candidates, autonomy_probs = _predict_ml_regime(seg_obj, ckpt_path, beam_size)
            source = "helium_ml"
        else:
            candidates = _predict_algebraic_fallback_regime(
                seg_obj,
                beam_size,
                is_flat_null=saliency.is_flat_null if single_regime else False,
                best_null=saliency.best_null if single_regime else None,
            )
            autonomy_probs = None
            source = "algebraic_fallback"

        if single_regime and saliency.is_flat_null:
            candidates = _ensure_flat_null_line_top(candidates, beam_size)

        predictions.append(
            RegimePrediction(
                interval=(float(tau_lo), float(tau_hi)),
                candidates=candidates,
                source=source,
                autonomy_probs=autonomy_probs,
            )
        )

    return InferenceResult(
        regimes=predictions,
        kink_taus=tuple(float(k) for k in saliency.kink_taus),
        checkpoint_used=str(ckpt_path) if ckpt_path is not None else None,
    )
