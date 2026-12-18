"""Stage I saliency perception: Multi-Null A Contrario Gate, NOT switches, LOO outliers."""

from __future__ import annotations

from lib.gauge import GaugeSlice
from lib.object_field import AnalogObject
from lib.saliency import SaliencyReport, analyze_saliency


def perceive(gauge: GaugeSlice, obj: AnalogObject) -> SaliencyReport:
    """Run Stage I saliency analysis on the gauge slice and Analog Object."""
    return analyze_saliency(gauge, obj)
