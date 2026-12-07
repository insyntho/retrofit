"""Agnostic regime-routed Mixture-of-Experts proposal network with abstention support."""

from retrofit.ml.checkpoint import load_moe, save_moe
from retrofit.ml.dataset import (
    OBJECT_TO_SHAPE_TYPE,
    SymmetricDataset,
    generate_symmetric_dataset,
    soft_targets_from_label_window,
)
from retrofit.ml.features import (
    N_CONTEXT_FEATURES,
    N_CURVE_CHANNELS,
    N_SAMPLES,
    extract_curve_features,
    extract_window_features,
    infer_curve_regime,
    infer_geometry_regime,
)
from retrofit.ml.moe import (
    REGIME_NAMES,
    ObjectExpert,
    ObjectMoE,
    RegimeRouter,
    SharedCurveEncoder,
    VerdictPrediction,
)
from retrofit.ml.train import compute_confusion_matrix, train_moe, train_moe_from_dataset

__all__ = [
    "N_CONTEXT_FEATURES",
    "N_CURVE_CHANNELS",
    "N_SAMPLES",
    "OBJECT_TO_SHAPE_TYPE",
    "ObjectExpert",
    "ObjectMoE",
    "REGIME_NAMES",
    "RegimeRouter",
    "SharedCurveEncoder",
    "SymmetricDataset",
    "VerdictPrediction",
    "compute_confusion_matrix",
    "extract_curve_features",
    "extract_window_features",
    "generate_symmetric_dataset",
    "infer_curve_regime",
    "infer_geometry_regime",
    "load_moe",
    "save_moe",
    "soft_targets_from_label_window",
    "train_moe",
    "train_moe_from_dataset",
]
