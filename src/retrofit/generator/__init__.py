"""Ground-truth synthetic curve and feature-box generator for per-Type Experts."""

from retrofit.generator.engine import (
    GeneratorConfig,
    TypeGenerator,
    evaluate_pipeline_on_truth,
    export_samples_jsonl,
    generate_boxer_dataset,
    generate_expert_dataset,
)
from retrofit.generator.recipes import CONFUSABLE_NEIGHBORS, sample_truth_recipe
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

__all__ = [
    "CONFUSABLE_NEIGHBORS",
    "VALID_SHAPE_TYPES",
    "FeatureBox",
    "GeneratedSample",
    "GeneratorConfig",
    "InvalidReason",
    "SamplingStyle",
    "ShapeType",
    "TruthCurve",
    "TypeGenerator",
    "add_observation_noise",
    "evaluate_pipeline_on_truth",
    "export_samples_jsonl",
    "generate_boxer_dataset",
    "generate_expert_dataset",
    "sample_timestamps",
    "sample_truth_recipe",
]
