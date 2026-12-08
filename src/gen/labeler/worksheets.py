"""Evidence worksheets: exact, wider, narrower, featureless and other-rune boxes per rune.

Every worksheet's label is *computed* by the expected-margin rule (``evidence.py``), never
assumed from how the box was drawn. The kind records how the box was sampled; the label
records what the dots inside support. Comparing the two is the sanity check (E-007).
"""

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from lib.curve import CurveConfig
from lib.types import FloatArray
from src.gen.engine import GeneratorConfig, RuneGenerator
from src.gen.labeler.evidence import (
    ExpectedWindow,
    expected_window,
    minimal_evidence_window,
    rival_deviation,
    window_edges,
)
from src.gen.labeler.label import WindowLabel, observations, verdict_from_margins
from src.gen.recipes import CONFUSABLE_NEIGHBORS
from src.gen.types import (
    CONFERENCE_RUNES,
    RUNE_TO_ALIAS,
    GeneratedSample,
    RuneSpec,
    ShapeType,
    resolve_rune,
)


class WorksheetKind(StrEnum):
    EXACT = "exact"
    WIDER = "wider"
    NARROWER = "narrower"
    FEATURELESS = "featureless"
    OTHER_TYPE = "other-type"
    NON_SEPARABLE = "non-separable"


@dataclass(frozen=True, slots=True)
class EvidenceWorksheet:
    """One (curve, window) question for the target rune's Expert, with a computed answer."""

    sample_id: str
    target_rune: RuneSpec
    source_rune: RuneSpec
    kind: WorksheetKind
    label: WindowLabel
    tau_start: float
    tau_end: float
    n_obs: int
    margin: float
    margins: dict[str, float]
    sample: GeneratedSample = field(repr=False)

    @property
    def target(self) -> ShapeType:
        return RUNE_TO_ALIAS[self.target_rune]

    @property
    def source_type(self) -> ShapeType:
        return RUNE_TO_ALIAS[self.source_rune]

    def to_dict(self) -> dict[str, Any]:
        tau, u = observations(self.sample.trace)
        return {
            "id": self.sample_id,
            "target-rune": self.target_rune.to_dict(),
            "source-rune": self.source_rune.to_dict(),
            "target": str(self.target_rune),
            "source-type": str(self.source_rune),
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
    target: RuneSpec,
    source: RuneSpec,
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
        target_rune=target,
        source_rune=source,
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
    sample: GeneratedSample, dots: FloatArray, rivals: Sequence[RuneSpec]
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
    target: RuneSpec | ShapeType | str,
    seed: int,
    *,
    delta: float = 4.0,
    min_dots: int = 5,
    config: GeneratorConfig | None = None,
    sample_prefix: str = "",
) -> list[EvidenceWorksheet]:
    """Draw one target curve (+ one other-rune curve) and emit all worksheet kinds for it."""
    target_rune = resolve_rune(target)
    cfg = config or GeneratorConfig(curve_config=CurveConfig())
    rng = np.random.default_rng(seed)
    rivals = CONFUSABLE_NEIGHBORS[target_rune]
    sample = RuneGenerator(target_rune, config=cfg).sample_positive(rng)
    tau_obs, _ = observations(sample.trace)
    dots = np.unique(tau_obs)
    td, ut, sig = sample.truth.time, sample.truth.height, sample.truth.noise
    pid = f"{sample_prefix}{target_rune.key}-{seed}"

    def ev(i: int, j: int) -> ExpectedWindow:
        lo, hi = window_edges(dots, i, j)
        return expected_window(td, ut, dots, target_rune, lo, hi, noise=sig)

    out: list[EvidenceWorksheet] = []
    best, ij = minimal_evidence_window(
        td, ut, dots, target_rune, noise=sig, delta=delta, min_dots=min_dots
    )
    if best is None or ij is None:
        full = ev(0, dots.size - 1)
        out.append(
            _sheet(
                f"{pid}-nonsep",
                target_rune,
                target_rune,
                WorksheetKind.NON_SEPARABLE,
                full,
                sample,
                delta,
            )
        )
        k = max(min_dots, dots.size // 2)
    else:
        i, j = ij
        k = j - i + 1
        out.append(
            _sheet(
                f"{pid}-exact", target_rune, target_rune, WorksheetKind.EXACT, best, sample, delta
            )
        )
        gl, gr = (int(rng.integers(0, 4)) for _ in range(2))
        if gl + gr == 0:
            gl = 1
        wi, wj = max(0, i - gl), min(dots.size - 1, j + gr)
        if (wi, wj) != (i, j):
            out.append(
                _sheet(
                    f"{pid}-wider",
                    target_rune,
                    target_rune,
                    WorksheetKind.WIDER,
                    ev(wi, wj),
                    sample,
                    delta,
                )
            )
        sl, sr = (int(rng.integers(0, 3)) for _ in range(2))
        if sl + sr == 0:
            sr = 1
        ni, nj = i + sl, j - sr
        if nj - ni + 1 >= 3:
            out.append(
                _sheet(
                    f"{pid}-narrower",
                    target_rune,
                    target_rune,
                    WorksheetKind.NARROWER,
                    ev(ni, nj),
                    sample,
                    delta,
                )
            )

    weights = _evidence_weights(sample, dots, rivals)
    for kk in range(min(k, dots.size), min_dots - 1, -1):
        fi, fj = _run_window(weights, kk, lowest=True)
        fw = ev(fi, fj)
        if np.isfinite(fw.margin) and fw.label(delta) is not WindowLabel.TYPE:
            out.append(
                _sheet(
                    f"{pid}-featureless",
                    target_rune,
                    target_rune,
                    WorksheetKind.FEATURELESS,
                    fw,
                    sample,
                    delta,
                )
            )
            break

    pool = [r for r in CONFERENCE_RUNES if r != target_rune]
    other = (
        rivals[int(rng.integers(0, len(rivals)))]
        if rng.random() < 0.72
        else pool[int(rng.integers(0, len(pool)))]
    )
    o_sample = RuneGenerator(other, config=cfg).sample_positive(rng)
    o_tau, _ = observations(o_sample.trace)
    o_dots = np.unique(o_tau)
    ko = min(max(k, min_dots), o_dots.size)
    best_o: ExpectedWindow | None = None
    o_warm: dict[RuneSpec, dict[str, FloatArray]] = {}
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
            neighbors=(target_rune,),
            warm=o_warm,
        )
        if best_o is None or cand.margin > best_o.margin:
            best_o = cand
    assert best_o is not None
    m_true = best_o.margin
    o_label = verdict_from_margins(target_rune, {other: -m_true}, delta)
    out.append(
        _sheet(
            f"{pid}-other-{other.key}",
            target_rune,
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


def _job(args: tuple[RuneSpec, int, float, int, str]) -> list[EvidenceWorksheet]:
    target, seed, delta, min_dots, prefix = args
    return worksheets_for_curve(target, seed, delta=delta, min_dots=min_dots, sample_prefix=prefix)


def generate_evidence_worksheets(
    target: RuneSpec | ShapeType | str,
    n_curves: int,
    *,
    seed: int = 0,
    delta: float = 4.0,
    min_dots: int = 5,
    n_jobs: int | None = None,
) -> list[EvidenceWorksheet]:
    """Emit evidence worksheets for ``n_curves`` curves of ``target`` (parallel over curves)."""
    target_rune = resolve_rune(target)
    child = np.random.SeedSequence([seed, CONFERENCE_RUNES.index(target_rune)]).spawn(n_curves)
    seeds = [int(c.generate_state(1)[0]) for c in child]
    jobs = [(target_rune, s, delta, min_dots, "") for s in seeds]
    workers = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_job, jobs))
    return [ws for batch in results for ws in batch]
