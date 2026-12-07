"""Agnostic regime-routed Mixture-of-Experts with built-in abstention (underdetermined) head."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from retrofit.ml.features import N_CONTEXT_FEATURES, N_CURVE_CHANNELS

REGIME_NAMES: tuple[str, ...] = (
    "flat_ramp",
    "monotonic_bend",
    "composite_pulse",
    "multi_wave",
)
_N_REGIMES = len(REGIME_NAMES)
_EMB_DIM = 64


@dataclass(frozen=True, slots=True)
class VerdictPrediction:
    """Calibrated prediction that can abstain ('underdetermined') with a contender shortlist."""

    status: str  # "type" or "underdetermined"
    p_identifiable: float
    top_object: str
    contenders: tuple[str, ...]
    ranked: list[tuple[str, float]]
    regimes: dict[str, float]


class _ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=5, padding=2, stride=stride)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (
            nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride)
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class SharedCurveEncoder(nn.Module):
    """Encodes the 12-channel Curve window and 14D window context with built-in normalization."""

    def __init__(
        self,
        in_channels: int = N_CURVE_CHANNELS,
        context_dim: int = N_CONTEXT_FEATURES,
        emb_dim: int = _EMB_DIM,
    ) -> None:
        super().__init__()
        self.register_buffer("ch_mean", torch.zeros(1, in_channels, 1))
        self.register_buffer("ch_std", torch.ones(1, in_channels, 1))
        self.register_buffer("ctx_mean", torch.zeros(1, context_dim))
        self.register_buffer("ctx_std", torch.ones(1, context_dim))

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.b1 = _ResBlock1D(48, 48, stride=1)
        self.b2 = _ResBlock1D(48, 64, stride=2)
        self.b3 = _ResBlock1D(64, 64, stride=2)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(context_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128 + 32, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def set_normalization(
        self,
        ch_mean: np.ndarray,
        ch_std: np.ndarray,
        ctx_mean: np.ndarray,
        ctx_std: np.ndarray,
    ) -> None:
        self.ch_mean.copy_(torch.as_tensor(ch_mean, dtype=torch.float32).view_as(self.ch_mean))
        self.ch_std.copy_(torch.as_tensor(ch_std, dtype=torch.float32).view_as(self.ch_std))
        self.ctx_mean.copy_(torch.as_tensor(ctx_mean, dtype=torch.float32).view_as(self.ctx_mean))
        self.ctx_std.copy_(torch.as_tensor(ctx_std, dtype=torch.float32).view_as(self.ctx_std))

    def forward(self, curve: Tensor, context: Tensor) -> Tensor:
        c_n = (curve - self.ch_mean) / self.ch_std
        ctx_n = (context - self.ctx_mean) / self.ctx_std
        feat = self.b3(self.b2(self.b1(self.stem(c_n))))
        joined = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1), self.ctx_mlp(ctx_n)], dim=-1)
        return self.proj(joined)


class RegimeRouter(nn.Module):
    """Routes curves across 4 dynamical regimes based on trajectory and window geometry."""

    def __init__(self, emb_dim: int = _EMB_DIM, context_dim: int = N_CONTEXT_FEATURES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim + context_dim, 32),
            nn.GELU(),
            nn.Linear(32, _N_REGIMES),
        )

    def forward(self, emb: Tensor, context: Tensor) -> Tensor:
        return torch.softmax(self.net(torch.cat([emb, context], dim=-1)), dim=-1)


class ObjectExpert(nn.Module):
    """Dedicated lightweight expert producing regime-conditioned scores for one Object."""

    def __init__(self, emb_dim: int = _EMB_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 32),
            nn.GELU(),
            nn.Linear(32, _N_REGIMES),
        )

    def forward(self, emb: Tensor) -> Tensor:
        return self.net(emb)


class ObjectMoE(nn.Module):
    """Decoupled Mixture-of-Experts with a calibrated identifiability/abstention head."""

    def __init__(self, object_names: Sequence[str]) -> None:
        super().__init__()
        if not object_names:
            raise ValueError("object_names must be non-empty")
        self.object_names = tuple(object_names)
        self.encoder = SharedCurveEncoder()
        self.router = RegimeRouter()
        self.experts = nn.ModuleList([ObjectExpert() for _ in self.object_names])
        self.ident_head = nn.Sequential(
            nn.Linear(_EMB_DIM + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def set_normalization(
        self,
        ch_mean: np.ndarray,
        ch_std: np.ndarray,
        ctx_mean: np.ndarray,
        ctx_std: np.ndarray,
    ) -> None:
        self.encoder.set_normalization(ch_mean, ch_std, ctx_mean, ctx_std)

    def forward_with_ident(self, curve: Tensor, context: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (class_logits, regime_probs, ident_logit)."""
        emb = self.encoder(curve, context)
        ctx_n = (context - self.encoder.ctx_mean) / self.encoder.ctx_std
        regime_probs = self.router(emb, ctx_n)
        expert_scores = torch.stack([expert(emb) for expert in self.experts], dim=1)
        logits = torch.sum(expert_scores * regime_probs.unsqueeze(1), dim=-1)

        probs = torch.softmax(logits, dim=-1)
        max_p = probs.amax(dim=-1, keepdim=True)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
        ident_logit = self.ident_head(torch.cat([emb, max_p, entropy], dim=-1)).squeeze(-1)
        return logits, regime_probs, ident_logit

    def forward(self, curve: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        logits, regime_probs, _ = self.forward_with_ident(curve, context)
        return logits, regime_probs

    def predict_verdict(
        self,
        curve: np.ndarray,
        context: np.ndarray,
        *,
        abstain_threshold: float = 0.5,
        contender_mass: float = 0.85,
        min_contender_prob: float = 0.12,
    ) -> VerdictPrediction:
        """Predict either a single Type or 'underdetermined' with the plausible contender set."""
        self.eval()
        dev = next(self.parameters()).device
        with torch.no_grad():
            c_t = torch.from_numpy(curve).unsqueeze(0).float().to(dev)
            ctx_t = torch.from_numpy(context).unsqueeze(0).float().to(dev)
            logits, regime_probs, ident_logit = self.forward_with_ident(c_t, ctx_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            r_probs = regime_probs.squeeze(0).cpu().numpy()
            p_ident = float(torch.sigmoid(ident_logit).item())

        ranked = sorted(
            zip(self.object_names, (float(p) for p in probs), strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        regimes = dict(zip(REGIME_NAMES, (float(p) for p in r_probs), strict=True))
        top_obj = ranked[0][0]

        if p_ident >= abstain_threshold:
            return VerdictPrediction(
                status="type",
                p_identifiable=p_ident,
                top_object=top_obj,
                contenders=(top_obj,),
                ranked=ranked,
                regimes=regimes,
            )

        contenders: list[str] = []
        mass = 0.0
        for name, prob in ranked:
            contenders.append(name)
            mass += prob
            if len(contenders) >= 2 and (mass >= contender_mass or prob < min_contender_prob):
                break
        return VerdictPrediction(
            status="underdetermined",
            p_identifiable=p_ident,
            top_object=top_obj,
            contenders=tuple(contenders),
            ranked=ranked,
            regimes=regimes,
        )

    def predict_ranked(
        self,
        curve: np.ndarray,
        context: np.ndarray,
    ) -> tuple[list[tuple[str, float]], dict[str, float]]:
        """Rank all registered Objects and return regime routing weights for one window."""
        pred = self.predict_verdict(curve, context)
        return pred.ranked, pred.regimes
