"""Dots -> straight segments -> C2 interpolating rail (static)."""

from __future__ import annotations

from lib.rail import Rail, build_rail

from .preprocess import Series


def build(series: Series) -> Rail:
    return build_rail(series.tn, series.yn)
