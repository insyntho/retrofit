"""Agnostic regime-routed Mixture-of-Experts with one dedicated expert per Object."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

REGIME_NAMES: tuple[str, ...] = (
    "flat_ramp",
    "monotonic_bend",
    "composite_pulse",
    "multi_wave",
)
_N_REGIMES = len(REGIME_NAMES)
_EMB_DIM = 48
_CONTEXT_DIM = 12


class SharedCurveEncoder(nn.Module):
    """Encodes the 6-channel trajectory crop and 12D box context into a 48D vector."""

    def __init__(self, context_dim: int = _CONTEXT_DIM, emb_dim: int = _EMB_DIM) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=5, padding=2, stride=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1, stride=2),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + context_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, curve: Tensor, context: Tensor) -> Tensor:
        feat = self.conv(curve)
        avg_pool = feat.mean(dim=-1)
        max_pool = feat.amax(dim=-1)
        joined = torch.cat([avg_pool, max_pool, context], dim=-1)
        return self.proj(joined)


class RegimeRouter(nn.Module):
    """Routes curves across 4 dynamical regimes based on trajectory and box geometry."""

    def __init__(self, emb_dim: int = _EMB_DIM, context_dim: int = _CONTEXT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim + context_dim, 24),
            nn.GELU(),
            nn.Linear(24, _N_REGIMES),
        )

    def forward(self, emb: Tensor, context: Tensor) -> Tensor:
        return torch.softmax(self.net(torch.cat([emb, context], dim=-1)), dim=-1)


class ObjectExpert(nn.Module):
    """Dedicated lightweight expert producing regime-conditioned scores for one Object."""

    def __init__(self, emb_dim: int = _EMB_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 24),
            nn.GELU(),
            nn.Linear(24, _N_REGIMES),
        )

    def forward(self, emb: Tensor) -> Tensor:
        return self.net(emb)


class ObjectMoE(nn.Module):
    """Decoupled Mixture-of-Experts dynamically sized to any sequence of Objects."""

    def __init__(self, object_names: Sequence[str]) -> None:
        super().__init__()
        if not object_names:
            raise ValueError("object_names must be non-empty")
        self.object_names = tuple(object_names)
        self.encoder = SharedCurveEncoder()
        self.router = RegimeRouter()
        self.experts = nn.ModuleList([ObjectExpert() for _ in self.object_names])

    def forward(self, curve: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        emb = self.encoder(curve, context)
        regime_probs = self.router(emb, context)
        expert_scores = torch.stack([expert(emb) for expert in self.experts], dim=1)
        logits = torch.sum(expert_scores * regime_probs.unsqueeze(1), dim=-1)
        return logits, regime_probs

    def predict_ranked(
        self,
        curve: np.ndarray,
        context: np.ndarray,
    ) -> tuple[list[tuple[str, float]], dict[str, float]]:
        """Rank all registered Objects and return regime routing weights for one window."""
        self.eval()
        dev = next(self.parameters()).device
        with torch.no_grad():
            c_t = torch.from_numpy(curve).unsqueeze(0).float().to(dev)
            ctx_t = torch.from_numpy(context).unsqueeze(0).float().to(dev)
            logits, regime_probs = self(c_t, ctx_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            r_probs = regime_probs.squeeze(0).cpu().numpy()

        ranked = sorted(
            zip(self.object_names, (float(p) for p in probs), strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        regimes = dict(zip(REGIME_NAMES, (float(p) for p in r_probs), strict=True))
        return ranked, regimes
