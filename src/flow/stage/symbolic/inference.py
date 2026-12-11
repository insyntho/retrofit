"""Rail -> one T2L ride -> Stage I reader (sees only the 1D trace)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from lib.grammar import word
from lib.rail import Rail
from lib.t2l import Trace, active_zones, ride
from src.model.reader.net import Reader
from src.model.reader.synth import GRID

ROOT = Path(__file__).resolve().parents[4]
CHECKPOINTS = (ROOT / "models" / "reader_neon.pt", Path("/mnt/project-files/models/reader_neon.pt"))


@dataclass
class Reading:
    tree_p: np.ndarray
    letter_p: np.ndarray
    word: str
    grid: np.ndarray
    zones: list[tuple[float, float]]


@lru_cache(maxsize=1)
def reader(path: str | None = None) -> Reader:
    p = Path(path) if path else next(c for c in CHECKPOINTS if c.exists())
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = Reader()
    m.load_state_dict(ck["state"])
    return m.eval()


def t2l(rail: Rail) -> Trace:
    return ride(rail.s, rail.theta, rail.kappa)


@torch.no_grad()
def read(trace: Trace, checkpoint: str | None = None) -> Reading:
    grid = np.linspace(0, trace.s[-1], GRID)
    X = np.stack([np.interp(grid, trace.s, c) for c in trace.stack()])[None].astype(np.float32)
    lt, ll = reader(checkpoint)(
        torch.from_numpy(X), torch.tensor([trace.s[-1]], dtype=torch.float32)
    )
    tree_p = lt.softmax(-1)[0].numpy()
    letter_p = ll.softmax(1)[0].numpy()
    return Reading(tree_p, letter_p, word(letter_p.argmax(0)), grid, active_zones(trace))
