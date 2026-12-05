"""Evidence worksheets: exact, wider, narrower, featureless and other-Type boxes per Type.

Every worksheet's label is *computed* by the expected-margin rule (``evidence.py``), never
assumed from how the box was drawn. The kind records how the box was sampled; the label
records what the dots inside support. Comparing the two is the sanity check (E-007).

Kinds:
- ``exact``: the narrowest window whose expected margin beats every rival by ``delta``.
- ``wider``: the exact window grown by 1-3 dots on one or both sides.
- ``narrower``: the exact window shrunk by 1-2 dots on one or both sides.
- ``featureless``: same dot count as the exact window, placed where the rivals copy the
  curve best (lowest evidence), e.g. a plateau or a straight stretch.
- ``other-type``: a window on a different Type's curve, placed where that curve is least
  like the target.
- ``non-separable``: the curve has no window that reaches ``delta``; the full graph is
  emitted so the Expert also sees honest "cannot tell" cases.
"""

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from retrofit.curve import CurveConfig
from retrofit.generator.engine import GeneratorConfig, TypeGenerator
from retrofit.generator.recipes import CONFUSABLE_NEIGHBORS
from retrofit.generator.types import VALID_SHAPE_TYPES, GeneratedSample, ShapeType
from retrofit.labeler.evidence import (
    ExpectedWindow,
    expected_window,
    minimal_evidence_window,
    rival_deviation,
    window_edges,
)
from retrofit.labeler.label import WindowLabel, observations, verdict_from_margins
from retrofit.types import FloatArray


class WorksheetKind(StrEnum):
    EXACT = "exact"
    WIDER = "wider"
    NARROWER = "narrower"
    FEATURELESS = "featureless"
    OTHER_TYPE = "other-type"
    NON_SEPARABLE = "non-separable"


@dataclass(frozen=True, slots=True)
class EvidenceWorksheet:
    """One (curve, window) question for the target Type's Expert, with a computed answer."""

    sample_id: str
    target: ShapeType
    source_type: ShapeType
    kind: WorksheetKind
    label: WindowLabel
    tau_start: float
    tau_end: float
    n_obs: int
    margin: float
    margins: dict[str, float]
    sample: GeneratedSample = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        tau, u = observations(self.sample.trace)
        return {
            "id": self.sample_id,
            "target": str(self.target),
            "source-type": str(self.source_type),
            "kind": str(self.kind),
            "label": str(self.label),
            "box": {
                "time-start": round(self.tau_start, 5),
                "time-end": round(self.tau_end, 5),
                "dots": self.n_obs,
            },
            "margin": None if not np.isfinite(self.margin) else round(self.margin, 3),
            "margins": {
                k: (None if not np.isfinite(v) else round(v, 3)) for k, v in self.margins.items()
            },
            "variant": self.sample.truth.variant,
            "noise": round(self.sample.truth.noise, 5),
            "sample": {
                "time": [round(float(x), 5) for x in tau],
                "height": [round(float(x), 5) for x in u],
            },
        }


def _sheet(
    sid: str,
    target: ShapeType,
    source: ShapeType,
    kind: WorksheetKind,
    win: ExpectedWindow,
    sample: GeneratedSample,
    delta: float,
    *,
    margin: float | None = None,
    label: WindowLabel | None = None,
) -> EvidenceWorksheet:
    m = win.margin if margin is None else margin
    label = label if label is not None else win.label(delta)
    return EvidenceWorksheet(
        sample_id=sid,
        target=target,
        source_type=source,
        kind=kind,
        label=label,
        tau_start=win.tau_start,
        tau_end=win.tau_end,
        n_obs=win.n_obs,
        margin=m,
        margins={str(k): float(v) for k, v in win.margins.items()},
        sample=sample,
    )


def _evidence_weights(
    sample: GeneratedSample, dots: FloatArray, rivals: Sequence[ShapeType]
) -> FloatArray:
    """Per-dot evidence min_R d_R(x)^2 / sigma^2 with rivals fit on the full graph."""
    sig2 = max(sample.truth.noise**2, 1e-10)
    per = [
        np.interp(
            dots,
            sample.truth.time,
            np.nan_to_num(rival_deviation(sample.truth.time, sample.truth.height, r)),
        )
        ** 2
        / sig2
        for r in rivals
    ]
    return np.min(np.vstack(per), axis=0)


def _run_window(weights: FloatArray, k: int, *, lowest: bool) -> tuple[int, int]:
    sums = np.convolve(weights, np.ones(k), mode="valid")
    i = int(np.argmin(sums) if lowest else np.argmax(sums))
    return i, i + k - 1


def worksheets_for_curve(
    target: ShapeType,
    seed: int,
    *,
    delta: float = 4.0,
    min_dots: int = 5,
    config: GeneratorConfig | None = None,
    sample_prefix: str = "",
) -> list[EvidenceWorksheet]:
    """Draw one target curve (+ one other-Type curve) and emit all worksheet kinds for it."""
    cfg = config or GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))
    rng = np.random.default_rng(seed)
    rivals = CONFUSABLE_NEIGHBORS[target]
    sample = TypeGenerator(target, config=cfg).sample_positive(rng)
    tau_obs, _ = observations(sample.trace)
    dots = np.unique(tau_obs)
    td, ut, sig = sample.truth.time, sample.truth.height, sample.truth.noise
    pid = f"{sample_prefix}{target.value}-{seed}"

    def ev(i: int, j: int) -> ExpectedWindow:
        lo, hi = window_edges(dots, i, j)
        return expected_window(td, ut, dots, target, lo, hi, noise=sig)

    out: list[EvidenceWorksheet] = []
    best, ij = minimal_evidence_window(
        td, ut, dots, target, noise=sig, delta=delta, min_dots=min_dots
    )
    if best is None or ij is None:
        full = ev(0, dots.size - 1)
        out.append(
            _sheet(
                f"{pid}-nonsep", target, target, WorksheetKind.NON_SEPARABLE, full, sample, delta
            )
        )
        k = max(min_dots, dots.size // 2)
    else:
        i, j = ij
        k = j - i + 1
        out.append(_sheet(f"{pid}-exact", target, target, WorksheetKind.EXACT, best, sample, delta))
        # wider: grow 1-3 dots on a random side (or both), clipped to the curve
        gl, gr = (int(rng.integers(0, 4)) for _ in range(2))
        if gl + gr == 0:
            gl = 1
        wi, wj = max(0, i - gl), min(dots.size - 1, j + gr)
        if (wi, wj) != (i, j):
            out.append(
                _sheet(
                    f"{pid}-wider", target, target, WorksheetKind.WIDER, ev(wi, wj), sample, delta
                )
            )
        # narrower: shrink 1-2 dots, keeping at least 3 dots
        sl, sr = (int(rng.integers(0, 3)) for _ in range(2))
        if sl + sr == 0:
            sr = 1
        ni, nj = i + sl, j - sr
        if nj - ni + 1 >= 3:
            out.append(
                _sheet(
                    f"{pid}-narrower",
                    target,
                    target,
                    WorksheetKind.NARROWER,
                    ev(ni, nj),
                    sample,
                    delta,
                )
            )

    # featureless: the stretch where rivals copy the curve best. Try the exact dot count
    # first, then fewer dots; keep the first window whose computed verdict is not TYPE and
    # whose rivals are all evaluable (so "unsure" comes from look-alikes, not from too few
    # dots). If none qualifies, the curve has no featureless stretch and none is emitted.
    weights = _evidence_weights(sample, dots, rivals)
    for kk in range(min(k, dots.size), min_dots - 1, -1):
        fi, fj = _run_window(weights, kk, lowest=True)
        fw = ev(fi, fj)
        if np.isfinite(fw.margin) and fw.label(delta) is not WindowLabel.TYPE:
            out.append(
                _sheet(
                    f"{pid}-featureless",
                    target,
                    target,
                    WorksheetKind.FEATURELESS,
                    fw,
                    sample,
                    delta,
                )
            )
            break

    # other-type: a confusable neighbor (72%) or any other Type. Among windows with the same
    # dot count, keep the one where the true Type beats the target by the most.
    pool = [t for t in VALID_SHAPE_TYPES if t is not target]
    other = (
        rivals[int(rng.integers(0, len(rivals)))]
        if rng.random() < 0.72
        else pool[int(rng.integers(0, len(pool)))]
    )
    o_sample = TypeGenerator(other, config=cfg).sample_positive(rng)
    o_tau, _ = observations(o_sample.trace)
    o_dots = np.unique(o_tau)
    ko = min(max(k, min_dots), o_dots.size)
    best_o: ExpectedWindow | None = None
    o_warm: dict[ShapeType, dict[str, FloatArray]] = {}
    for oi in range(o_dots.size - ko + 1):
        lo, hi = window_edges(o_dots, oi, oi + ko - 1)
        cand = expected_window(
            o_sample.truth.time,
            o_sample.truth.height,
            o_dots,
            other,
            lo,
            hi,
            noise=o_sample.truth.noise,
            neighbors=(target,),
            warm=o_warm,
        )
        if best_o is None or cand.margin > best_o.margin:
            best_o = cand
    assert best_o is not None
    # Same rule as every other kind: the label is what the dots support. If even the most
    # unlike window still favours the target, this other-Type curve is a local look-alike
    # and the sheet says so (E-007).
    m_true = best_o.margin
    o_label = verdict_from_margins(target, {other: -m_true}, delta)
    out.append(
        _sheet(
            f"{pid}-other-{other.value}",
            target,
            other,
            WorksheetKind.OTHER_TYPE,
            best_o,
            o_sample,
            delta,
            margin=-m_true,
            label=o_label,
        )
    )
    return out


def _job(args: tuple[ShapeType, int, float, int, str]) -> list[EvidenceWorksheet]:
    target, seed, delta, min_dots, prefix = args
    return worksheets_for_curve(target, seed, delta=delta, min_dots=min_dots, sample_prefix=prefix)


def generate_evidence_worksheets(
    target: ShapeType,
    n_curves: int,
    *,
    seed: int = 0,
    delta: float = 4.0,
    min_dots: int = 5,
    n_jobs: int | None = None,
) -> list[EvidenceWorksheet]:
    """Emit evidence worksheets for ``n_curves`` curves of ``target`` (parallel over curves)."""
    child = np.random.SeedSequence([seed, VALID_SHAPE_TYPES.index(target)]).spawn(n_curves)
    seeds = [int(c.generate_state(1)[0]) for c in child]
    jobs = [(target, s, delta, min_dots, "") for s in seeds]
    workers = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_job, jobs))
    return [ws for batch in results for ws in batch]
