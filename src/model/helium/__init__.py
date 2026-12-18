"""Helium continuous-time Log-NCDE + Grammar-Masked CFG neural package."""

from __future__ import annotations

from src.model.helium.decoder import GrammarAutomaton, MaskedCFGDecoder
from src.model.helium.encoder import BOUNDARY_DIM, LOGSIG_DIM, LogNCDEEncoder
from src.model.helium.gpu_object import (
    build_object_batch,
    chunked_logsig_d3_batch,
    featurize_batch,
)
from src.model.helium.gpu_synth import GPUSynthGenerator
from src.model.helium.net import (
    HELIUM_PRESETS,
    HeliumConfig,
    HeliumModel,
    load_checkpoint,
    save_checkpoint,
)

__all__ = [
    "BOUNDARY_DIM",
    "HELIUM_PRESETS",
    "LOGSIG_DIM",
    "GPUSynthGenerator",
    "GrammarAutomaton",
    "HeliumConfig",
    "HeliumModel",
    "LogNCDEEncoder",
    "MaskedCFGDecoder",
    "build_object_batch",
    "chunked_logsig_d3_batch",
    "featurize_batch",
    "load_checkpoint",
    "save_checkpoint",
]
