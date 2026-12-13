"""The learned part of Level 1: "is this letter run a real rune, or a wiggle that melts into ε?"

Letters and charges are exact sign math (stage1/runes.py). What sign math can't tell you is whether a short
A-run 3 samples long is a feature of the curve or a ripple the rail added between dots. That call used to be a
hand-set cutoff (2-3% of the peak). Here it is a tiny network (2 layers of 32) trained on synthetic curves
where we know the truth: a run is "real" if the TRUE curve's trace has the same letter there (train/data.py).

Plain words: an MLP ("multi-layer perceptron") is just a few rounds of "weighted sum, then bend". Input = 19
numbers measured on the run itself (rune_features), output = one probability.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from krypton.stage1.runes import CHARGES, LETTERS

N_KEEPER_FEATS = 19


def rune_features(
    m: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    sway: np.ndarray,
    tension: np.ndarray,
    i0: int,
    i1: int,
    letter: str,
    charge: str,
    t_dots: np.ndarray,
    ctx: dict,
) -> np.ndarray:
    """19 numbers measured on samples [i0, i1) of the trace, all relative to the string's own scale."""
    n = len(m)
    sl = slice(i0, i1)
    ms = m[sl]
    ss = s[sl]
    t0, t1 = float(t[i0]), float(t[i1 - 1])
    dt = max(t1 - t0, 1e-6)
    area = float(np.abs(np.trapezoid(ms, ss))) if i1 - i0 > 1 else 0.0
    n_dots = int(np.sum((t_dots >= t0) & (t_dots <= t1)))
    k = int(np.clip(np.searchsorted(t_dots, 0.5 * (t0 + t1)), 1, len(t_dots) - 1))
    spacing = float(t_dots[k] - t_dots[k - 1])
    f = np.zeros(N_KEEPER_FEATS, dtype=np.float32)
    f[0] = np.log((i1 - i0) / n)
    f[1] = np.log(dt)
    f[2] = area / ctx["area"]
    f[3] = float(np.abs(ms).max()) / ctx["scale"]
    f[4] = float(np.abs(ms).mean()) / ctx["scale"]
    f[5] = np.log1p(n_dots)
    f[6] = np.log(spacing / dt)
    f[7] = float(np.ptp(ms)) / ctx["scale"]
    f[8] = float(np.abs(tension[sl]).max()) / ctx["tension"]
    f[9] = float(np.ptp(sway[sl])) / ctx["sway"]
    if letter in LETTERS[1:]:
        f[10 + LETTERS.index(letter) - 1] = 1.0
    if charge in CHARGES[1:]:
        f[14 + CHARGES.index(charge) - 1] = 1.0
    f[18] = 0.5 * (t0 + t1)
    return f


def string_context(m: np.ndarray, s: np.ndarray, sway: np.ndarray, tension: np.ndarray) -> dict:
    return {
        "scale": max(float(np.abs(m).max()), 1e-12),
        "area": max(float(np.trapezoid(np.abs(m), s)), 1e-12),
        "tension": max(float(np.abs(tension).max()), 1e-12),
        "sway": max(float(np.ptp(sway)), 1e-12),
    }


class Keeper(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_KEEPER_FEATS, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def prob(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros(0)
        return torch.sigmoid(self(torch.as_tensor(feats, dtype=torch.float32))).numpy().astype(np.float64)
