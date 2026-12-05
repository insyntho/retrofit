"""Per-Type Expert generator, Boxer multi-box generator, JSONL exporter, and truth evaluator."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from retrofit.curve.builder import Curve, CurveConfig, build_curve, extract_window_summary
from retrofit.generator.recipes import (
    CONFUSABLE_NEIGHBORS,
    _build_box_on_curve,
    perturb_bad_box,
    sample_pure_noise_recipe,
    sample_slope_kink_recipe,
    sample_step_jump_recipe,
    sample_truth_recipe,
)
from retrofit.generator.sampling import add_observation_noise, sample_timestamps
from retrofit.generator.types import (
    VALID_SHAPE_TYPES,
    FeatureBox,
    GeneratedSample,
    InvalidReason,
    SamplingStyle,
    ShapeType,
    TruthCurve,
)
from retrofit.io.contract import build_trace
from retrofit.types import FloatArray

_SAMPLING_STYLES: tuple[SamplingStyle, ...] = (
    SamplingStyle.UNIFORM_JITTER,
    SamplingStyle.FRONT_LOADED,
    SamplingStyle.CLUSTERED_GAP,
    SamplingStyle.REPLICATES,
)


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Knobs controlling Curve reconstruction, noise amplitude, sampling mix, and negative mix."""

    curve_config: CurveConfig = field(
        default_factory=lambda: CurveConfig(include_ghosts=True, n_data_ghosts=12)
    )
    noise_range: tuple[float, float] = (0.005, 0.045)
    sampling_weights: tuple[float, float, float, float] = (0.35, 0.30, 0.15, 0.20)
    other_type_frac: float = 0.50
    bad_box_frac: float = 0.25
    pure_noise_frac: float = 0.125
    shock_frac: float = 0.125
    n_truth: int = 128


def _truth_derivatives(tau: FloatArray, height: FloatArray) -> tuple[FloatArray, FloatArray]:
    slope = np.gradient(height, tau, edge_order=2)
    d2 = np.gradient(slope, tau, edge_order=2)
    bend = d2 / np.power(1.0 + slope * slope, 1.5)
    return slope, bend


def _pick_sampling_style(rng: np.random.Generator, weights: tuple[float, ...]) -> SamplingStyle:
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    idx = int(rng.choice(len(_SAMPLING_STYLES), p=w))
    return _SAMPLING_STYLES[idx]


def _pick_invalid_reason(rng: np.random.Generator, cfg: GeneratorConfig) -> InvalidReason:
    reasons = (
        InvalidReason.OTHER_TYPE,
        InvalidReason.BAD_BOX,
        InvalidReason.PURE_NOISE,
        InvalidReason.STEP_JUMP,
        InvalidReason.SLOPE_KINK,
    )
    probs = np.array(
        [
            cfg.other_type_frac,
            cfg.bad_box_frac,
            cfg.pure_noise_frac,
            0.5 * cfg.shock_frac,
            0.5 * cfg.shock_frac,
        ],
        dtype=np.float64,
    )
    probs /= float(np.sum(probs))
    return reasons[int(rng.choice(len(reasons), p=probs))]


def _synthesize_trace_and_curve(
    recipe_type: ShapeType | None,
    recipe_fn_override: InvalidReason | None,
    rng: np.random.Generator,
    cfg: GeneratorConfig,
) -> tuple[Any, Curve, TruthCurve, dict[str, Any]]:
    """Sample valid non-degenerate trace + continuous Curve + normalized TruthCurve."""
    for attempt in range(25):
        style = _pick_sampling_style(rng, cfg.sampling_weights)
        t_obs, n_rep = sample_timestamps(rng, style)
        t_dense = np.linspace(float(t_obs[0]), float(t_obs[-1]), cfg.n_truth, dtype=np.float64)

        try:
            if recipe_fn_override is InvalidReason.PURE_NOISE:
                rec = sample_pure_noise_recipe(rng, t_obs, t_dense)
                noise_frac = float(rng.uniform(0.02, 0.08))
            elif recipe_fn_override is InvalidReason.STEP_JUMP:
                rec = sample_step_jump_recipe(rng, t_obs, t_dense)
                noise_frac = float(rng.uniform(*cfg.noise_range))
            elif recipe_fn_override is InvalidReason.SLOPE_KINK:
                rec = sample_slope_kink_recipe(rng, t_obs, t_dense)
                noise_frac = float(rng.uniform(*cfg.noise_range))
            else:
                assert recipe_type is not None
                rec = sample_truth_recipe(recipe_type, rng, t_obs, t_dense)
                noise_frac = float(rng.uniform(*cfg.noise_range))
        except (RuntimeError, ValueError):
            if attempt >= 20:
                raise
            continue

        y_obs_clean = np.asarray(rec["y_obs"], dtype=np.float64)
        y_den_clean = np.asarray(rec["y_dense"], dtype=np.float64)
        if not np.all(np.isfinite(y_obs_clean)) or not np.all(np.isfinite(y_den_clean)):
            continue
        if float(np.max(y_obs_clean)) <= 1e-6:
            continue

        y_obs_noisy = add_observation_noise(
            rng, y_obs_clean, noise_frac=noise_frac, n_replicates=n_rep
        )
        if not np.all(np.isfinite(y_obs_noisy)) or float(np.max(y_obs_noisy)) <= 1e-6:
            continue

        trace = build_trace(t_obs, y_obs_noisy, output_name="Y")
        curve = build_curve(trace, config=cfg.curve_config)

        tau_dense = trace.scale.to_tau(t_dense)
        u_dense = trace.scale.to_u(y_den_clean)
        slope_den, bend_den = _truth_derivatives(tau_dense, u_dense)
        amp = max(float(np.ptp(y_obs_clean)), 0.1 * float(np.max(y_obs_clean)), 1e-6)
        true_noise_u = float(noise_frac * amp / max(trace.scale.y_scale, 1e-9))

        ideal_boxes = tuple(
            _build_box_on_curve(b_type, b_t0, b_t1, b_land, curve, valid=True)
            for b_type, b_t0, b_t1, b_land in rec["raw_boxes"]
        )
        truth = TruthCurve(
            time=tau_dense,
            height=u_dense,
            slope=slope_den,
            bend=bend_den,
            params=rec["params"],
            variant=rec["variant"],
            noise=true_noise_u,
            sampling_style=style,
            ideal_boxes=ideal_boxes,
        )
        return trace, curve, truth, rec

    raise RuntimeError("Failed to synthesize non-degenerate trace after 25 attempts")


class TypeGenerator:
    """Single-Type Expert generator emitting ideal positive episodes and typed INVALID negatives."""

    def __init__(
        self,
        target_type: ShapeType,
        *,
        config: GeneratorConfig | None = None,
    ) -> None:
        if target_type is ShapeType.INVALID:
            raise ValueError("TypeGenerator target_type must be a concrete ShapeType, not INVALID")
        self.target_type = target_type
        self.config = config if config is not None else GeneratorConfig()

    def sample_positive(
        self,
        rng: np.random.Generator,
        *,
        sample_id: str = "",
    ) -> GeneratedSample:
        """Sample a verified positive instance of target_type paired with its ideal FeatureBox."""
        trace, curve, truth, _ = _synthesize_trace_and_curve(
            self.target_type, None, rng, self.config
        )
        ideal_box = truth.ideal_boxes[0]
        box_metrics = extract_window_summary(curve, ideal_box.time_start, ideal_box.time_end)
        return GeneratedSample(
            sample_id=sample_id or f"{self.target_type.value}-pos",
            target_type=self.target_type,
            label=self.target_type,
            valid=True,
            invalid_reason=None,
            trace=trace,
            curve=curve,
            truth=truth,
            target_box=ideal_box,
            box_metrics=box_metrics,
        )

    def sample_negative(
        self,
        rng: np.random.Generator,
        *,
        sample_id: str = "",
        reason: InvalidReason | None = None,
    ) -> GeneratedSample:
        """Sample an INVALID negative (confusable other-type, bad-box, pure-noise, or shock)."""
        chosen_reason = (
            reason if reason is not None else _pick_invalid_reason(rng, self.config)
        )

        if chosen_reason is InvalidReason.OTHER_TYPE:
            neighbors = CONFUSABLE_NEIGHBORS.get(
                self.target_type,
                tuple(t for t in VALID_SHAPE_TYPES if t is not self.target_type),
            )
            if rng.random() < 0.72 and neighbors:
                other_type = neighbors[int(rng.integers(0, len(neighbors)))]
            else:
                pool = [t for t in VALID_SHAPE_TYPES if t is not self.target_type]
                other_type = pool[int(rng.integers(0, len(pool)))]

            trace, curve, truth, _ = _synthesize_trace_and_curve(
                other_type, None, rng, self.config
            )
            base_box = truth.ideal_boxes[0]
            neg_box = FeatureBox(
                shape_type=other_type,
                time_start=base_box.time_start,
                time_end=base_box.time_end,
                height_min=base_box.height_min,
                height_max=base_box.height_max,
                arc_start=base_box.arc_start,
                arc_end=base_box.arc_end,
                landmark_time=base_box.landmark_time,
                valid=False,
                invalid_reason=InvalidReason.OTHER_TYPE,
            )
        elif chosen_reason is InvalidReason.BAD_BOX:
            trace, curve, truth, _ = _synthesize_trace_and_curve(
                self.target_type, None, rng, self.config
            )
            neg_box = perturb_bad_box(rng, truth.ideal_boxes[0], curve, self.target_type)
        else:
            trace, curve, truth, _ = _synthesize_trace_and_curve(
                None, chosen_reason, rng, self.config
            )
            base_box = truth.ideal_boxes[0]
            neg_box = FeatureBox(
                shape_type=ShapeType.INVALID,
                time_start=base_box.time_start,
                time_end=base_box.time_end,
                height_min=base_box.height_min,
                height_max=base_box.height_max,
                arc_start=base_box.arc_start,
                arc_end=base_box.arc_end,
                landmark_time=base_box.landmark_time,
                valid=False,
                invalid_reason=chosen_reason,
            )

        box_metrics = extract_window_summary(curve, neg_box.time_start, neg_box.time_end)
        return GeneratedSample(
            sample_id=sample_id or f"{self.target_type.value}-neg-{chosen_reason.value}",
            target_type=self.target_type,
            label=ShapeType.INVALID,
            valid=False,
            invalid_reason=chosen_reason,
            trace=trace,
            curve=curve,
            truth=truth,
            target_box=neg_box,
            box_metrics=box_metrics,
        )

    def generate(
        self,
        n_positive: int,
        n_negative: int,
        *,
        seed: int = 0,
    ) -> list[GeneratedSample]:
        """Generate balanced list of positive and INVALID examples deterministically."""
        rng = np.random.default_rng(seed)
        samples: list[GeneratedSample] = []
        for idx in range(n_positive):
            samples.append(
                self.sample_positive(rng, sample_id=f"{self.target_type.value}-pos-{idx:04d}")
            )
        for idx in range(n_negative):
            samples.append(
                self.sample_negative(rng, sample_id=f"{self.target_type.value}-neg-{idx:04d}")
            )
        order = rng.permutation(len(samples))
        return [samples[int(i)] for i in order]


def generate_expert_dataset(
    target_type: ShapeType,
    *,
    n_positive: int = 50,
    n_negative: int = 50,
    seed: int = 0,
    config: GeneratorConfig | None = None,
) -> list[GeneratedSample]:
    """Convenience wrapper to generate a binary TYPE vs INVALID Expert training set."""
    gen = TypeGenerator(target_type, config=config)
    return gen.generate(n_positive, n_negative, seed=seed)


def generate_boxer_dataset(
    *,
    samples_per_type: int = 20,
    seed: int = 0,
    config: GeneratorConfig | None = None,
) -> list[GeneratedSample]:
    """Generate a balanced Stage-1 feature-framing dataset spanning all 11 ShapeTypes."""
    cfg = config if config is not None else GeneratorConfig()
    seeds = np.random.SeedSequence(seed).spawn(len(VALID_SHAPE_TYPES))
    out: list[GeneratedSample] = []
    for s_type, child_seed in zip(VALID_SHAPE_TYPES, seeds, strict=True):
        gen = TypeGenerator(s_type, config=cfg)
        rng = np.random.default_rng(int(child_seed.generate_state(1)[0]))
        for idx in range(samples_per_type):
            out.append(gen.sample_positive(rng, sample_id=f"boxer-{s_type.value}-{idx:04d}"))
    return out


def export_samples_jsonl(
    samples: list[GeneratedSample],
    path: str | Path,
    *,
    include_series: bool = False,
) -> Path:
    """Write GeneratedSample records to a UTF-8 JSONL file using thing-hyphen keys."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            row = json.dumps(sample.to_dict(include_series=include_series), separators=(",", ":"))
            fh.write(row)
            fh.write("\n")
    return out_path


def evaluate_pipeline_on_truth(samples: list[GeneratedSample]) -> dict[str, Any]:
    """Score pen admissibility, noise estimator accuracy, and ghost-gate separation vs truth."""
    if not samples:
        raise ValueError("samples must be non-empty")

    mono_hits: list[bool] = []
    ceil_viols: list[float] = []
    noise_ratios: list[float] = []
    pos_bends: list[float] = []
    noise_bends: list[float] = []

    for smp in samples:
        stab = smp.curve.stability
        is_mono = bool(np.all(np.diff(smp.curve.time) > 0.0))
        if stab is not None:
            is_mono = is_mono and stab.all_monotonic
        mono_hits.append(is_mono)
        ceil_viols.append(float(smp.curve.ceiling_violation))

        if smp.truth.noise > 1e-4:
            noise_ratios.append(float(smp.curve.noise / smp.truth.noise))

        if stab is not None:
            peak_gated = float(np.max(np.abs(stab.bend_gated)))
            if smp.invalid_reason is InvalidReason.PURE_NOISE:
                noise_bends.append(peak_gated)
            elif smp.valid and smp.target_type is not ShapeType.LINEAR:
                pos_bends.append(peak_gated)

    max_viol = max(ceil_viols)
    pass_rate = float(np.mean(np.asarray(ceil_viols) <= 1e-6))

    if noise_ratios:
        arr_nr = np.asarray(noise_ratios, dtype=np.float64)
        nr_p25 = float(np.percentile(arr_nr, 25.0))
        nr_med = float(np.median(arr_nr))
        nr_p75 = float(np.percentile(arr_nr, 75.0))
    else:
        nr_p25 = nr_med = nr_p75 = math.nan

    pos_med = float(np.median(pos_bends)) if pos_bends else 0.0
    noise_med = float(np.median(noise_bends)) if noise_bends else 0.0

    return {
        "sample-count": len(samples),
        "monotonic-rate": round(float(np.mean(mono_hits)), 5),
        "ceiling-pass-rate": round(pass_rate, 5),
        "max-ceiling-violation": round(max_viol, 6),
        "noise-ratio-p25": round(nr_p25, 4),
        "noise-ratio-median": round(nr_med, 4),
        "noise-ratio-p75": round(nr_p75, 4),
        "ghost-gate-positive-bend-max-median": round(pos_med, 4),
        "ghost-gate-pure-noise-bend-max-median": round(noise_med, 4),
    }
