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
from src.gen.labeler.families import frontier_runes, rivals_for
from src.gen.labeler.label import WindowLabel, observations, verdict_from_margins
from src.gen.types import GeneratedSample, Rune, resolve_rune


class WorksheetKind(StrEnum):
    EXACT = "exact"
    WIDER = "wider"
    NARROWER = "narrower"
    FEATURELESS = "featureless"
    OTHER_RUNE = "other-rune"
    NON_SEPARABLE = "non-separable"


@dataclass(frozen=True, slots=True)
class EvidenceWorksheet:
    """One (curve, window) question for the target rune's Expert, with a computed answer."""

    sample_id: str
    target_rune: Rune
    source_rune: Rune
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
            "target-rune": self.target_rune.to_dict(),
            "source-rune": self.source_rune.to_dict(),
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
    target: Rune,
    source: Rune,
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
    sample: GeneratedSample, dots: FloatArray, rivals: Sequence[Rune]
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
    target: Rune | str,
    seed: int,
    *,
    delta: float = 4.0,
    min_dots: int = 5,
    config: GeneratorConfig | None = None,
    sample_prefix: str = "",
) -> list[EvidenceWorksheet]:
    """Generate the evidence worksheets from one curve of ``target`` plus one rival curve."""
    target_rune = resolve_rune(target)
    cfg = config if config is not None else GeneratorConfig(curve_config=CurveConfig())
    rng = np.random.default_rng(seed)
    prefix = sample_prefix or f"{target_rune.key}-s{seed}"
    rivals = rivals_for(target_rune)

    sample = RuneGenerator(target_rune, config=cfg).sample_positive(rng, sample_id=f"{prefix}-pos")
    tau, _ = observations(sample.trace)
    dots = np.unique(tau)
    sig = sample.truth.noise
    t_dense, u_true = sample.truth.time, sample.truth.height

    best, best_ij = minimal_evidence_window(
        t_dense,
        u_true,
        dots,
        target_rune,
        noise=sig,
        delta=delta,
        min_dots=min_dots,
        neighbors=rivals,
    )
    out: list[EvidenceWorksheet] = []

    if best is not None and best_ij is not None:
        i0, j0 = best_ij
        out.append(
            _sheet(
                f"{prefix}-exact",
                target_rune,
                target_rune,
                WorksheetKind.EXACT,
                best,
                sample,
                delta,
            )
        )

        # Wider: expand toward the full graph if not already spanning every dot.
        if i0 > 0 or j0 < dots.size - 1:
            iw = max(0, i0 - max(1, (dots.size - (j0 - i0 + 1)) // 2))
            jw = min(dots.size - 1, j0 + max(1, (dots.size - (j0 - i0 + 1) + 1) // 2))
            lo, hi = window_edges(dots, iw, jw)
            w = expected_window(
                t_dense, u_true, dots, target_rune, lo, hi, noise=sig, neighbors=rivals
            )
            out.append(
                _sheet(
                    f"{prefix}-wider",
                    target_rune,
                    target_rune,
                    WorksheetKind.WIDER,
                    w,
                    sample,
                    delta,
                )
            )

        # Narrower: trim the edge dot carrying less evidence; guaranteed non-RUNE by minimality.
        if j0 - i0 + 1 > min_dots:
            left = expected_window(
                t_dense,
                u_true,
                dots,
                target_rune,
                *window_edges(dots, i0 + 1, j0),
                noise=sig,
                neighbors=rivals,
            )
            right = expected_window(
                t_dense,
                u_true,
                dots,
                target_rune,
                *window_edges(dots, i0, j0 - 1),
                noise=sig,
                neighbors=rivals,
            )
            narrow = left if left.margin <= right.margin else right
            out.append(
                _sheet(
                    f"{prefix}-narrower",
                    target_rune,
                    target_rune,
                    WorksheetKind.NARROWER,
                    narrow,
                    sample,
                    delta,
                )
            )
    else:
        full = expected_window(
            t_dense, u_true, dots, target_rune, 0.0, 1.0, noise=sig, neighbors=rivals
        )
        out.append(
            _sheet(
                f"{prefix}-nonsep",
                target_rune,
                target_rune,
                WorksheetKind.NON_SEPARABLE,
                full,
                sample,
                delta,
            )
        )

    # Featureless: the quietest k-dot stretch of this same curve (where rivals barely deviate).
    if dots.size > min_dots:
        weights = _evidence_weights(sample, dots, rivals)
        k = min(max(min_dots, dots.size // 3), dots.size - 1)
        fi, fj = _run_window(weights, k, lowest=True)
        lo, hi = window_edges(dots, fi, fj)
        fw = expected_window(
            t_dense, u_true, dots, target_rune, lo, hi, noise=sig, neighbors=rivals
        )
        if np.isfinite(fw.margin) and fw.label(delta) is not WindowLabel.RUNE:
            out.append(
                _sheet(
                    f"{prefix}-featureless",
                    target_rune,
                    target_rune,
                    WorksheetKind.FEATURELESS,
                    fw,
                    sample,
                    delta,
                )
            )

    # Other-rune: a curve from a confusable rival, evaluated as if it were target_rune.
    rival_pool = rivals or tuple(r for r in frontier_runes() if r != target_rune)
    rival = rival_pool[int(rng.integers(0, len(rival_pool)))]
    rsample = RuneGenerator(rival, config=cfg).sample_positive(rng, sample_id=f"{prefix}-other")
    rtau, _ = observations(rsample.trace)
    rdots = np.unique(rtau)
    rsig = rsample.truth.noise
    eval_rivals = tuple(dict.fromkeys((*rivals, rival)))
    rb = rsample.target_box
    if int(np.sum((rdots >= rb.time_start - 1e-12) & (rdots <= rb.time_end + 1e-12))) >= min_dots:
        lo, hi = rb.time_start, rb.time_end
    else:
        lo, hi = 0.0, 1.0
    rw = expected_window(
        rsample.truth.time,
        rsample.truth.height,
        rdots,
        target_rune,
        lo,
        hi,
        noise=rsig,
        neighbors=eval_rivals,
    )
    other_label = verdict_from_margins(target_rune, rw.margins, delta)
    out.append(
        _sheet(
            f"{prefix}-other",
            target_rune,
            rival,
            WorksheetKind.OTHER_RUNE,
            rw,
            rsample,
            delta,
            label=other_label,
        )
    )
    return out


def _worker(args: tuple[Rune, int, float, int, GeneratorConfig, str]) -> list[EvidenceWorksheet]:
    target, seed, delta, min_dots, cfg, prefix = args
    return worksheets_for_curve(
        target, seed, delta=delta, min_dots=min_dots, config=cfg, sample_prefix=prefix
    )


def generate_evidence_worksheets(
    target: Rune | str,
    n_curves: int,
    *,
    seed: int = 0,
    delta: float = 4.0,
    min_dots: int = 5,
    config: GeneratorConfig | None = None,
    n_jobs: int | None = None,
) -> list[EvidenceWorksheet]:
    """Generate evidence worksheets from ``n_curves`` draws of ``target`` (deterministic)."""
    target_rune = resolve_rune(target)
    cfg = config if config is not None else GeneratorConfig(curve_config=CurveConfig())
    child_seeds = np.random.SeedSequence(seed).spawn(n_curves)
    tasks = [
        (
            target_rune,
            int(s.generate_state(1)[0]),
            delta,
            min_dots,
            cfg,
            f"{target_rune.key}-c{i:04d}",
        )
        for i, s in enumerate(child_seeds)
    ]
    workers = n_jobs if n_jobs is not None else max(1, os.cpu_count() or 1)
    if workers == 1 or n_curves <= 1:
        batches = [_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, n_curves)) as pool:
            batches = list(pool.map(_worker, tasks))
    return [w for batch in batches for w in batch]
