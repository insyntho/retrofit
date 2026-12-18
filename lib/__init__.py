"""Retrofit core mathematical geometry, analog object, log-signature, and saliency modules."""

from __future__ import annotations

from lib.gauge import GaugeSlice, make_gauge
from lib.logsig import (
    B_LYN,
    LOGSIG_DIM_D3,
    P_LYN,
    chen_combine_d3,
    chunked_logsig_d3,
    object_path,
    path_logsig_d3,
    path_signature_d3,
    signature_to_logsig_d3,
    step_signature_d3,
)
from lib.object_field import LAM_GRID, MESH_M, AnalogObject, build_object
from lib.saliency import SaliencyReport, analyze_saliency

__all__ = [
    "AnalogObject",
    "B_LYN",
    "GaugeSlice",
    "LAM_GRID",
    "LOGSIG_DIM_D3",
    "MESH_M",
    "P_LYN",
    "SaliencyReport",
    "analyze_saliency",
    "build_object",
    "chen_combine_d3",
    "chunked_logsig_d3",
    "make_gauge",
    "object_path",
    "path_logsig_d3",
    "path_signature_d3",
    "signature_to_logsig_d3",
    "step_signature_d3",
]
