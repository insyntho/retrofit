"""Rune reader: one shared encoder over the string's ride channels, factorized heads.

Heads: y (plain/log/logit), x (plain/log), m (1/2), osc (bool), mixed (bool, a composition of
pieces rather than one rune), and a per-position "interesting" logit (bend vs straight).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.reader.data import N_CH



class _Block(nn.Module):
    def __init__(self, c: int, dil: int) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil)
        self.n1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 3, padding=1)
        self.n2 = nn.BatchNorm1d(c)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n2(self.c2(h)))


class RuneReader(nn.Module):
    def __init__(self, n_ch: int = N_CH, n_ctx: int = 12, emb: int = 128, width: int = 64) -> None:
        super().__init__()
        _C = width
        self.register_buffer("ch_mean", torch.zeros(1, n_ch, 1))
        self.register_buffer("ch_std", torch.ones(1, n_ch, 1))
        self.register_buffer("ctx_mean", torch.zeros(1, n_ctx))
        self.register_buffer("ctx_std", torch.ones(1, n_ctx))
        self.stem = nn.Sequential(nn.Conv1d(n_ch, _C, 5, padding=2), nn.BatchNorm1d(_C), nn.GELU())
        self.blocks = nn.Sequential(*[_Block(_C, d) for d in (1, 2, 4, 8, 1)])
        self.ctx = nn.Sequential(nn.Linear(n_ctx, 32), nn.LayerNorm(32), nn.GELU())
        self.proj = nn.Sequential(nn.Linear(2 * _C + 32, emb), nn.LayerNorm(emb), nn.GELU(), nn.Dropout(0.1))
        self.head_y = nn.Linear(emb, 3)
        self.head_x = nn.Linear(emb, 2)
        self.head_m = nn.Linear(emb, 2)
        self.head_osc = nn.Linear(emb, 1)
        self.head_mixed = nn.Linear(emb, 1)
        self.seg = nn.Sequential(nn.Conv1d(_C + emb, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 1, 1))

    def set_norm(self, ch_mean, ch_std, ctx_mean, ctx_std) -> None:  # noqa: ANN001
        for buf, v in ((self.ch_mean, ch_mean), (self.ch_std, ch_std), (self.ctx_mean, ctx_mean), (self.ctx_std, ctx_std)):
            buf.copy_(torch.as_tensor(v, dtype=torch.float32).view_as(buf))

    def forward(self, ch: Tensor, ctx: Tensor) -> dict[str, Tensor]:
        h = self.blocks(self.stem((ch - self.ch_mean) / self.ch_std))
        c = self.ctx((ctx - self.ctx_mean) / self.ctx_std)
        e = self.proj(torch.cat([h.mean(-1), h.amax(-1), c], -1))
        seg_in = torch.cat([h, e[:, :, None].expand(-1, -1, h.shape[-1])], 1)
        return {
            "y": self.head_y(e),
            "x": self.head_x(e),
            "m": self.head_m(e),
            "osc": self.head_osc(e).squeeze(-1),
            "mixed": self.head_mixed(e).squeeze(-1),
            "seg": self.seg(seg_in).squeeze(1),
        }
