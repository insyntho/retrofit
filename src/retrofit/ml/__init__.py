"""Agnostic regime-routed Mixture-of-Experts proposal network."""

from retrofit.ml.checkpoint import load_moe, save_moe
from retrofit.ml.dataset import SymmetricDataset, generate_symmetric_dataset
from retrofit.ml.features import extract_window_features, infer_geometry_regime
from retrofit.ml.moe import REGIME_NAMES, ObjectExpert, ObjectMoE, RegimeRouter, SharedCurveEncoder
from retrofit.ml.train import compute_confusion_matrix, train_moe, train_moe_from_dataset

__all__ = [
    "ObjectExpert",
    "ObjectMoE",
    "REGIME_NAMES",
    "RegimeRouter",
    "SharedCurveEncoder",
    "SymmetricDataset",
    "compute_confusion_matrix",
    "extract_window_features",
    "generate_symmetric_dataset",
    "infer_geometry_regime",
    "load_moe",
    "save_moe",
    "train_moe",
    "train_moe_from_dataset",
]
