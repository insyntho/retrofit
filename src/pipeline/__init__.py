"""Retrofit end-to-end pipeline entrypoints."""

from __future__ import annotations

from typing import Any

__all__ = ["run_full", "run_stage1"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.pipeline import run as _run

        return getattr(_run, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
