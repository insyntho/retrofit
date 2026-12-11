"""Stage I reader: sees only the 1D T2L trace; returns a tree distribution and a word."""

from __future__ import annotations

import torch
from torch import nn

from lib.grammar import LETTERS, TEMPLATES

IN_CH = 9


def features(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    peak = X.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    logS = torch.log(S)[:, None, None].expand(-1, 1, X.shape[-1])
    return torch.cat([X / peak, torch.asinh(X), logS], 1)


class Block(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, w),
            nn.GELU(),
            nn.Conv1d(w, w, 5, padding=2 * d, dilation=d),
            nn.GroupNorm(8, w),
            nn.GELU(),
            nn.Conv1d(w, w, 5, padding=2 * d, dilation=d),
        )

    def forward(self, x):
        return x + self.net(x)


class Reader(nn.Module):
    def __init__(self, width: int = 128, depth: int = 10):
        super().__init__()
        self.stem = nn.Conv1d(IN_CH, width, 7, padding=3)
        self.blocks = nn.Sequential(*[Block(width, 2 ** (i % 5)) for i in range(depth)])
        self.tree = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, len(TEMPLATES))
        )
        self.letter = nn.Conv1d(width, len(LETTERS), 1)

    def forward(self, X, S):
        h = self.blocks(self.stem(features(X, S)))
        pooled = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.tree(pooled), self.letter(h)
