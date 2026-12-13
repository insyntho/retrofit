"""The suggester network and the ranker the compressor calls.

Net: dilated 1D convolutions over the 4-channel trace (receptive field ~ the whole grid),
mean + max pooling, the scalars appended, an MLP to one logit per library piece.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..grammar.library import Piece, library
from .features import N_SCALARS, features

CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "suggester.pt"


class Suggester(nn.Module):
    def __init__(self, n_pieces: int, width: int = 128):
        super().__init__()
        layers, c = [], 4
        for d in (1, 2, 4, 8, 16, 32, 1, 2, 4, 8):
            layers += [
                nn.Conv1d(c, width, 5, padding=2 * d, dilation=d),
                nn.GELU(),
                nn.BatchNorm1d(width),
            ]
            c = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(2 * width + N_SCALARS, 512), nn.GELU(), nn.Linear(512, n_pieces)
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1), s], -1))


def load(path: Path = CHECKPOINT) -> Suggester:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob["keys"] != [p.key for p in library()]:
        raise ValueError("suggester was trained on a different library")
    net = Suggester(len(blob["keys"]), blob["width"])
    net.load_state_dict(blob["state"])
    return net.eval()


class Ranker:
    """rank(span, piece) -> score, for one box of dots. One forward pass per span, cached."""

    def __init__(self, net: Suggester, tau: np.ndarray, v: np.ndarray):
        self.net, self.tau, self.v = net, tau, v
        self.index = {p.key: i for i, p in enumerate(library())}
        self.cache: dict[tuple[float, float], np.ndarray] = {}

    @torch.no_grad()
    def scores(self, lo: float, hi: float) -> np.ndarray:
        key = (round(lo, 9), round(hi, 9))
        if key not in self.cache:
            inside = (self.tau >= lo) & (self.tau <= hi)
            f = features(self.tau[inside], self.v[inside])
            if f is None:
                self.cache[key] = np.zeros(len(self.index))
            else:
                x = torch.from_numpy(f[0][None]).float()
                s = torch.from_numpy(f[1][None]).float()
                self.cache[key] = torch.log_softmax(self.net(x, s), -1)[0].numpy()
        return self.cache[key]

    def __call__(self, span, piece: Piece) -> float:
        return float(self.scores(span.lo, span.hi)[self.index[piece.key]])
