"""Rank the reader's tree candidates (most probable first, smaller tree on ties)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lib.grammar import TEMPLATES, Template

from .inference import Reading


@dataclass
class Candidate:
    template: Template
    p: float

    @property
    def name(self):
        return self.template.name


def candidates(reading: Reading, k: int = 5, mass: float = 0.99) -> list[Candidate]:
    order = sorted(
        range(len(TEMPLATES)),
        key=lambda i: (-round(float(reading.tree_p[i]), 3), TEMPLATES[i].size),
    )
    out, acc = [], 0.0
    for i in order:
        out.append(Candidate(TEMPLATES[i], float(reading.tree_p[i])))
        acc += reading.tree_p[i]
        if len(out) >= k or acc >= mass:
            break
    return out


def letter_strip(reading: Reading) -> np.ndarray:
    return reading.letter_p.argmax(0)
