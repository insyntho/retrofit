"""Krypton sensory frontend: dots -> C2 rail -> causal T2L -> (256, 5) tensor."""

from krypton.sense.rail import Rail, build_rail, normalize_dots
from krypton.sense.t2l import Trace, dots_to_tensor, ride, trace_to_tensor
from krypton.sense.word import (
    CHARGED_RUNE_NAMES,
    NUM_CHARGED_RUNES,
    charged_rune_labels,
    diagnostic_word,
)

__all__ = [
    "CHARGED_RUNE_NAMES",
    "NUM_CHARGED_RUNES",
    "Rail",
    "Trace",
    "build_rail",
    "charged_rune_labels",
    "diagnostic_word",
    "dots_to_tensor",
    "normalize_dots",
    "ride",
    "trace_to_tensor",
]
