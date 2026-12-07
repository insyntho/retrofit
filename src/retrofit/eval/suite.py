"""Curated and random ground-truth evaluation suite for Retrofit."""

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from retrofit.io.contract import build_trace
from retrofit.ml.moe import ObjectMoE
from retrofit.objects.base import Object
from retrofit.objects.coupled import DampedWave
from retrofit.objects.nonlinear import Hill
from retrofit.objects.registry import default_objects
from retrofit.types import DiscoveryResult, FloatArray, TraceData
from retrofit.verify.discover import discover

_HORIZON_MULT = 1.2
_N_REALITY = 120


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Test case pairing sparse noisy observations with true ODE dynamics."""

    title: str
    true_object: str | None
    trace: TraceData
    t_reality: FloatArray
    y_reality: FloatArray | None


@dataclass(frozen=True, slots=True)
class EvalOutcome:
    """Evaluation outcome comparing Retrofit's prediction and simulation against reality."""

    case: EvalCase
    discovery: DiscoveryResult
    matched_truth: bool
    top3_matched: bool
    reality_nrmse: float | None
    future_nrmse: float | None
    elapsed_s: float


def _uneven_timestamps(rng: np.random.Generator, n_pts: int) -> FloatArray:
    t0 = float(rng.uniform(0.0, 4.0))
    span = float(10.0 ** rng.uniform(0.8, 2.1))
    grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    jitter = rng.uniform(-0.25 / n_pts, 0.25 / n_pts, size=n_pts)
    jitter[0] = 0.0
    jitter[-1] = 0.0
    tau = np.sort(np.clip(grid + jitter, 0.0, 1.0))
    return t0 + tau * span


def build_curated_cases(seed: int = 7) -> list[EvalCase]:
    """Build 4 diverse ground-truth ODE stress tests plus 1 non-ODE OOD control."""
    rng = np.random.default_rng(seed)
    cases: list[EvalCase] = []

    t1 = np.array([0, 4, 8, 12, 18, 25, 35, 48, 65, 85, 105, 120], dtype=np.float64)
    t1_real = np.linspace(0.0, 120.0 * _HORIZON_MULT, _N_REALITY, dtype=np.float64)

    def bateman(t_q: FloatArray) -> FloatArray:
        return 10.0 * (0.11 / (0.11 - 0.025)) * (np.exp(-0.025 * t_q) - np.exp(-0.11 * t_q))

    y1_obs = np.maximum(bateman(t1) + rng.normal(0.0, 0.18, size=t1.size), 0.0)
    g1 = np.full_like(t1, np.nan)
    g1[0] = 10.0
    cases.append(
        EvalCase(
            title="Pulse (Glucose -> CO2)",
            true_object="Pulse",
            trace=build_trace(t1, y1_obs, output_name="CO2", inputs={"Glucose": g1}),
            t_reality=t1_real,
            y_reality=bateman(t1_real),
        )
    )

    t2 = np.linspace(0.0, 100.0, 16, dtype=np.float64)
    t2_real = np.linspace(0.0, 100.0 * _HORIZON_MULT, _N_REALITY, dtype=np.float64)
    t2_all = np.unique(np.concatenate([t2, t2_real]))
    y2_all = Hill().sample_synthetic(np.random.default_rng(seed + 11), t2_all)
    y2_clean = y2_all[np.searchsorted(t2_all, t2)]
    y2_real = y2_all[np.searchsorted(t2_all, t2_real)]
    y2_obs = np.maximum(y2_clean + rng.normal(0.0, 0.02 * float(np.max(y2_clean)), t2.size), 0.0)
    cases.append(
        EvalCase(
            title="Hill Switch (Cooperative)",
            true_object="Hill",
            trace=build_trace(t2, y2_obs, output_name="GFP"),
            t_reality=t2_real,
            y_reality=y2_real,
        )
    )

    t3 = np.linspace(0.0, 100.0, 16, dtype=np.float64)
    t3_real = np.linspace(0.0, 100.0 * _HORIZON_MULT, _N_REALITY, dtype=np.float64)

    def biexp(t_q: FloatArray) -> FloatArray:
        return 7.0 * np.exp(-0.18 * t_q) + 3.0 * np.exp(-0.015 * t_q)

    y3_obs = np.maximum(biexp(t3) + rng.normal(0.0, 0.12, size=t3.size), 0.0)
    cases.append(
        EvalCase(
            title="BiExponential (2-Comp Decay)",
            true_object="BiExponential",
            trace=build_trace(t3, y3_obs, output_name="Conc"),
            t_reality=t3_real,
            y_reality=biexp(t3_real),
        )
    )

    t4 = np.linspace(0.0, 100.0, 30, dtype=np.float64)
    t4_real = np.linspace(0.0, 100.0 * _HORIZON_MULT, _N_REALITY, dtype=np.float64)
    t4_all = np.unique(np.concatenate([t4, t4_real]))
    y4_all = DampedWave().sample_synthetic(np.random.default_rng(seed + 23), t4_all)
    y4_clean = y4_all[np.searchsorted(t4_all, t4)]
    y4_real = y4_all[np.searchsorted(t4_all, t4_real)]
    y4_obs = np.maximum(y4_clean + rng.normal(0.0, 0.02 * float(np.max(y4_clean)), t4.size), 0.0)
    cases.append(
        EvalCase(
            title="DampedWave (Feedback)",
            true_object="DampedWave",
            trace=build_trace(t4, y4_obs, output_name="Resp"),
            t_reality=t4_real,
            y_reality=y4_real,
        )
    )

    t5 = np.linspace(0.0, 100.0, 14, dtype=np.float64)
    y5 = np.array([10, 8, 6, 4, 2, 0.5, 0.2, 0.5, 2, 4, 6, 8, 9.5, 10], dtype=np.float64)
    cases.append(
        EvalCase(
            title="Non-ODE V-Cliff (OOD Control)",
            true_object=None,
            trace=build_trace(t5, y5, output_name="Chaos"),
            t_reality=np.linspace(0.0, 120.0, _N_REALITY, dtype=np.float64),
            y_reality=None,
        )
    )
    return cases


def sample_random_cases(
    objects: Sequence[Object] | None = None,
    *,
    n_cases: int = 4,
    seed: int = 42,
) -> list[EvalCase]:
    """Generate random sparse noisy ODE graphs paired with noiseless future reality."""
    catalog = tuple(objects) if objects is not None else default_objects()
    rng = np.random.default_rng(seed)

    indices = np.arange(len(catalog))
    chosen: list[Object] = []
    while len(chosen) < n_cases:
        rng.shuffle(indices)
        for idx in indices:
            chosen.append(catalog[int(idx)])
            if len(chosen) >= n_cases:
                break

    cases: list[EvalCase] = []
    for k, obj in enumerate(chosen):
        n_pts = int(rng.integers(10, 26))
        t_obs = _uneven_timestamps(rng, n_pts)
        t_end_real = float(t_obs[0]) + _HORIZON_MULT * float(t_obs[-1] - t_obs[0])
        t_real = np.linspace(float(t_obs[0]), t_end_real, _N_REALITY, dtype=np.float64)
        t_all = np.unique(np.concatenate([t_obs, t_real]))

        y_all = obj.sample_synthetic(rng, t_all)
        y_clean = np.maximum(y_all[np.searchsorted(t_all, t_obs)], 0.0)
        y_real = np.maximum(y_all[np.searchsorted(t_all, t_real)], 0.0)

        noise_frac = float(rng.uniform(0.015, 0.045))
        amp = max(float(np.ptp(y_clean)), 0.1 * float(np.max(y_clean)), 1e-6)
        y_obs = np.maximum(y_clean + rng.normal(0.0, noise_frac * amp, size=n_pts), 0.0)
        trace = build_trace(t_obs, y_obs, output_name="Y")
        cases.append(
            EvalCase(
                title=f"Random #{k + 1} (Truth: {obj.name}, N={n_pts})",
                true_object=obj.name,
                trace=trace,
                t_reality=t_real,
                y_reality=y_real,
            )
        )
    return cases


def evaluate_cases(
    cases: Sequence[EvalCase],
    *,
    objects: Sequence[Object] | None = None,
    moe: ObjectMoE | None = None,
    top_k: int | None = None,
) -> list[EvalOutcome]:
    """Run discover() on each EvalCase and score both Object match and future trajectory error."""
    outcomes: list[EvalOutcome] = []
    for case in cases:
        t0 = time.perf_counter()
        res = discover(case.trace, objects=objects, moe=moe, top_k=top_k)
        elapsed = time.perf_counter() - t0

        if case.true_object is None:
            matched = res.status == "none_found"
            top3_matched = matched
        else:
            top_names = [c.object_name for c in res.candidates[:3]]
            matched = (
                res.status == "ok" and bool(res.candidates) and top_names[0] == case.true_object
            )
            top3_matched = res.status == "ok" and case.true_object in top_names

        reality_nrmse: float | None = None
        future_nrmse: float | None = None
        if case.y_reality is not None and res.status == "ok" and res.candidates:
            winner = res.candidates[0]
            y_pred_real = np.interp(case.t_reality, winner.t_sim, winner.y_sim)
            y_scale = max(float(np.max(case.y_reality)), case.trace.scale.y_scale, 1e-9)
            reality_nrmse = float(np.sqrt(np.mean((y_pred_real - case.y_reality) ** 2)) / y_scale)
            fut_mask = case.t_reality > float(case.trace.t[-1])
            if np.any(fut_mask):
                future_nrmse = float(
                    np.sqrt(np.mean((y_pred_real[fut_mask] - case.y_reality[fut_mask]) ** 2))
                    / y_scale
                )

        outcomes.append(
            EvalOutcome(
                case=case,
                discovery=res,
                matched_truth=matched,
                top3_matched=top3_matched,
                reality_nrmse=reality_nrmse,
                future_nrmse=future_nrmse,
                elapsed_s=elapsed,
            )
        )
    return outcomes
