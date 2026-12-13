"""Module A: Two-Stage Causal S4D Encoder with Charged-Rune Wrapper Bottleneck.

Stage 1A (Local Raw Sensor):
  2 Causal S4D layers ride raw (t, moment, sway, tension, motor) -> emit:
    - 17 charged-rune probabilities (ε, A+, A-, A+1/2, A-1/2, ...)
    - inner local data payload wrapped inside the rune's meta-wrapper (FiLM-conditioned on rune probs)

Stage 1B (Global Rune Reasoner):
  2 Causal S4D layers zoom out and operate ONLY on the wrapped charged-rune stream
  (never directly on raw T2L), while the inner payload remains inspectable inside each rune!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from krypton.legacy_v4.model.s4d import CausalS4DLayer
from krypton.legacy_v4.word import NUM_CHARGED_RUNES


class _S4DBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.s4d = CausalS4DLayer(d_model=d_model, d_state=d_state, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.s4d(self.norm(x))


class S4DEncoder(nn.Module):
    """Local Raw S4D -> 17 Charged-Rune Wrapper -> Global Rune S4D.

    Returns (H_runes: (B, L, D), h_global: (B, D), rune_logits: (B, L, 17)).
    """

    def __init__(
        self,
        in_channels: int = 5,
        d_model: int = 128,
        d_state: int = 64,
        n_local_layers: int = 2,
        n_global_layers: int = 2,
        n_layers: int | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if n_layers is not None:
            n_local_layers = max(1, n_layers // 2)
            n_global_layers = max(1, n_layers - n_local_layers)
        self.d_model = d_model
        self.in_proj = nn.Linear(in_channels, d_model)

        # Stage 1A: Local Raw S4D reading raw (t, T2L)
        self.local_blocks = nn.ModuleList(
            [_S4DBlock(d_model=d_model, d_state=d_state, dropout=dropout) for _ in range(n_local_layers)]
        )
        self.local_norm = nn.LayerNorm(d_model)

        # Charged-Rune Wrapper: explicit 17-class rune head + FiLM-wrapped inner data payload
        self.rune_head = nn.Linear(d_model, NUM_CHARGED_RUNES)
        self.rune_embed = nn.Linear(NUM_CHARGED_RUNES, d_model, bias=False)
        self.payload_proj = nn.Linear(d_model, d_model)
        self.wrapper_gate = nn.Linear(NUM_CHARGED_RUNES, d_model)
        self.wrapper_norm = nn.LayerNorm(d_model)

        # Stage 1B: Global Rune S4D operating ONLY on the wrapped charged-rune stream!
        self.global_blocks = nn.ModuleList(
            [_S4DBlock(d_model=d_model, d_state=d_state, dropout=dropout) for _ in range(n_global_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.global_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, L, 5) -> (H_runes: (B, L, D), h_global: (B, D), rune_logits: (B, L, 17))."""
        # Stage 1A: local raw analysis
        h_raw = self.in_proj(x)
        for blk in self.local_blocks:
            h_raw = blk(h_raw)
        h_raw = self.local_norm(h_raw)

        # Emit 17 charged-rune probs and wrap inner local payload inside the rune meta-wrapper
        rune_logits = self.rune_head(h_raw)  # (B, L, 17)
        rune_probs = F.softmax(rune_logits, dim=-1)  # (B, L, 17)
        rune_meta = self.rune_embed(rune_probs)  # (B, L, D)
        inner_payload = self.payload_proj(h_raw) * torch.sigmoid(self.wrapper_gate(rune_probs))
        h_wrapped = self.wrapper_norm(rune_meta + inner_payload)

        # Stage 1B: zoom out — global S4D sees ONLY the wrapped charged runes!
        h = h_wrapped
        for blk in self.global_blocks:
            h = blk(h)
        h = self.final_norm(h)
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        h_global = self.global_proj(torch.cat([mean_pool, max_pool], dim=-1))
        return h, h_global, rune_logits
