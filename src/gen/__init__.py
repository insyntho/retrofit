"""Ground-truth synthetic curve and feature-box generator built on Charts and Runes."""

from src.gen.engine import (
    GeneratorConfig,
    RuneGenerator,
    evaluate_pipeline_on_truth,
    export_samples_jsonl,
    generate_boxer_dataset,
    generate_expert_dataset,
)
from src.gen.labeler.families import frontier_runes, rivals_for
from src.gen.recipes import sample_truth_recipe
from src.gen.sampling import add_observation_noise, sample_timestamps
from src.gen.types import (
    Chart,
    FeatureBox,
    GeneratedSample,
    InvalidReason,
    Rune,
    RuneCombo,
    SamplingStyle,
    TruthCurve,
    XAxis,
    YAxis,
    is_nested_in,
    resolve_rune,
)

__all__ = [
    "Chart",
    "FeatureBox",
    "GeneratedSample",
    "GeneratorConfig",
    "InvalidReason",
    "Rune",
    "RuneCombo",
    "RuneGenerator",
    "SamplingStyle",
    "TruthCurve",
    "XAxis",
    "YAxis",
    "add_observation_noise",
    "evaluate_pipeline_on_truth",
    "export_samples_jsonl",
    "frontier_runes",
    "generate_boxer_dataset",
    "generate_expert_dataset",
    "is_nested_in",
    "resolve_rune",
    "rivals_for",
    "sample_timestamps",
    "sample_truth_recipe",
]
