"""HeliumModel: End-to-End Continuous-Time Log-NCDE + Grammar-Masked CFG Network.

Combines :class:`src.model.helium.encoder.LogNCDEEncoder` and
:class:`src.model.helium.decoder.MaskedCFGDecoder` with configuration presets
(``"small"``, ``"standard"``, ``"large"``), exact grammar-masked label-smoothed
multi-task loss, structured beam inference, and checkpoint serialization.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.grammar import PAD, VOCAB_SIZE
from src.model.helium.decoder import MaskedCFGDecoder
from src.model.helium.encoder import BOUNDARY_DIM, LOGSIG_DIM, LogNCDEEncoder

HELIUM_PRESETS: dict[str, dict[str, Any]] = {
    "small": {
        "d_model": 192,
        "n_layers": 4,
        "block_dim": 8,
        "n_blocks": 24,
        "d_ctrl": 32,
        "ffn_hidden": 160,
        "n_pool_queries": 4,
        "n_cross_heads": 4,
        "dropout": 0.05,
    },
    "standard": {
        "d_model": 384,
        "n_layers": 6,
        "block_dim": 8,
        "n_blocks": 48,
        "d_ctrl": 48,
        "ffn_hidden": 256,
        "n_pool_queries": 4,
        "n_cross_heads": 6,
        "dropout": 0.05,
    },
    "large": {
        "d_model": 512,
        "n_layers": 8,
        "block_dim": 8,
        "n_blocks": 64,
        "d_ctrl": 64,
        "ffn_hidden": 384,
        "n_pool_queries": 4,
        "n_cross_heads": 8,
        "dropout": 0.08,
    },
}


@dataclass
class HeliumConfig:
    """Architecture and multi-task loss configuration for :class:`HeliumModel`."""

    d_model: int = 384
    n_layers: int = 6
    block_dim: int = 8
    n_blocks: int = 48
    d_ctrl: int = 48
    ffn_hidden: int = 256
    n_pool_queries: int = 4
    n_cross_heads: int = 6
    dropout: float = 0.05
    chunk_logsig_dim: int = LOGSIG_DIM
    global_logsig_dim: int = LOGSIG_DIM
    boundary_dim: int = BOUNDARY_DIM
    n_chunks: int = 32
    aux_autonomy_weight: float = 0.25
    aux_op_flags_weight: float = 0.35
    aux_extremum_weight: float = 0.15

    def __post_init__(self) -> None:
        if self.n_blocks * self.block_dim != self.d_model:
            if self.d_model % self.block_dim == 0:
                self.n_blocks = self.d_model // self.block_dim
            else:
                raise ValueError(
                    f"d_model ({self.d_model}) must equal n_blocks ({self.n_blocks}) * "
                    f"block_dim ({self.block_dim})."
                )
        if self.d_model % self.n_cross_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_cross_heads ({self.n_cross_heads})."
            )

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> HeliumConfig:
        """Construct a :class:`HeliumConfig` from a named preset."""
        if name not in HELIUM_PRESETS:
            raise ValueError(
                f"Unknown Helium preset {name!r}. Choose from {tuple(HELIUM_PRESETS)}."
            )
        kwargs = dict(HELIUM_PRESETS[name])
        kwargs.update(overrides)
        return cls(**kwargs)


class HeliumModel(nn.Module):
    """Continuous-time Log-NCDE encoder + grammar-masked autoregressive CFG decoder."""

    def __init__(self, cfg: HeliumConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else HeliumConfig()

        self.encoder = LogNCDEEncoder(
            d_model=self.cfg.d_model,
            n_layers=self.cfg.n_layers,
            block_dim=self.cfg.block_dim,
            d_ctrl=self.cfg.d_ctrl,
            ffn_hidden=self.cfg.ffn_hidden,
            n_pool_queries=self.cfg.n_pool_queries,
            dropout=self.cfg.dropout,
            chunk_logsig_dim=self.cfg.chunk_logsig_dim,
            global_logsig_dim=self.cfg.global_logsig_dim,
            boundary_dim=self.cfg.boundary_dim,
        )
        self.decoder = MaskedCFGDecoder(
            d_model=self.cfg.d_model,
            n_cross_heads=self.cfg.n_cross_heads,
            ffn_hidden=self.cfg.ffn_hidden,
            dropout=self.cfg.dropout,
        )

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> HeliumModel:
        """Instantiate a :class:`HeliumModel` from a named :class:`HeliumConfig` preset."""
        return cls(HeliumConfig.from_preset(name, **overrides))

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return total parameter count."""
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def forward(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Encode continuous path log-signatures and decode symbolic CFG + auxiliary heads."""
        path_states, global_ctx = self.encoder(chunk_logsig, global_logsig, boundary_feats)
        return self.decoder(path_states, global_ctx, target_tokens=target_tokens)

    def compute_loss(
        self,
        out: Mapping[str, torch.Tensor | None],
        batch: Mapping[str, torch.Tensor],
        label_smoothing: float = 0.03,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute grammar-masked CFG cross-entropy + multi-task auxiliary losses.

        Label smoothing mass is distributed strictly over the legal grammar tokens
        at each step so masked ``-inf`` entries never introduce NaNs in forward or
        backward passes.
        """
        token_logits = out["token_logits"]
        if token_logits is None:
            raise ValueError(
                "compute_loss requires out['token_logits'] (pass target_tokens to forward)."
            )

        target_tokens = batch["target_tokens"]
        targets = target_tokens[:, 1:]  # [B, L]
        valid_mask = out.get("valid_mask")
        if valid_mask is None:
            valid_mask = self.decoder.grammar.sequence_valid_mask(target_tokens[:, :-1])

        non_pad = targets != PAD
        logits_f32 = token_logits.float()

        # Guard against malformed all-False rows while keeping exact -inf on illegal tokens.
        has_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = valid_mask.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid.squeeze(-1))
        masked_logits = logits_f32.masked_fill(~safe_mask, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        safe_log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))

        safe_targets = targets.clamp(0, VOCAB_SIZE - 1)
        smooth = float(label_smoothing)
        if smooth > 0.0:
            n_valid = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1).float()
            eff_smooth = torch.where(n_valid > 1.0, smooth, torch.zeros_like(n_valid))
            q_smooth = (eff_smooth / n_valid) * valid_mask.float()
            one_hot = F.one_hot(safe_targets, num_classes=VOCAB_SIZE).float()
            q_target = (1.0 - eff_smooth) * one_hot + q_smooth
            pos_loss = -(q_target * safe_log_probs).sum(dim=-1)
        else:
            pos_loss = -safe_log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)

        denom = non_pad.float().sum().clamp_min(1.0)
        cfg_loss = (pos_loss * non_pad.float()).sum() / denom

        total_loss = cfg_loss
        metrics: dict[str, float] = {}

        # Auxiliary autonomy classification CE.
        autonomy_logits = out["autonomy_logits"]
        assert autonomy_logits is not None
        if "autonomy_idx" in batch:
            aut_targets = batch["autonomy_idx"].long()
            autonomy_loss = F.cross_entropy(autonomy_logits.float(), aut_targets)
            total_loss = total_loss + self.cfg.aux_autonomy_weight * autonomy_loss
            autonomy_acc = (autonomy_logits.argmax(dim=-1) == aut_targets).float().mean()
            metrics["autonomy_loss"] = float(autonomy_loss.detach().item())
            metrics["autonomy_acc"] = float(autonomy_acc.detach().item())

        # Auxiliary multi-label primitive flags BCE.
        op_flag_logits = out["op_flag_logits"]
        assert op_flag_logits is not None
        if "op_flags" in batch:
            op_targets = batch["op_flags"].float()
            op_flags_loss = F.binary_cross_entropy_with_logits(op_flag_logits.float(), op_targets)
            total_loss = total_loss + self.cfg.aux_op_flags_weight * op_flags_loss
            op_acc = ((op_flag_logits > 0.0) == (op_targets > 0.5)).float().mean()
            metrics["op_flags_loss"] = float(op_flags_loss.detach().item())
            metrics["op_flags_acc"] = float(op_acc.detach().item())

        # Auxiliary interior extremum binary BCE.
        extremum_logit = out["extremum_logit"]
        assert extremum_logit is not None
        if "has_extremum" in batch:
            ext_targets = batch["has_extremum"].float()
            extremum_loss = F.binary_cross_entropy_with_logits(extremum_logit.float(), ext_targets)
            total_loss = total_loss + self.cfg.aux_extremum_weight * extremum_loss
            ext_acc = ((extremum_logit > 0.0) == (ext_targets > 0.5)).float().mean()
            metrics["extremum_loss"] = float(extremum_loss.detach().item())
            metrics["extremum_acc"] = float(ext_acc.detach().item())

        with torch.no_grad():
            preds = masked_logits.argmax(dim=-1)
            tok_correct = ((preds == targets) & non_pad).float().sum() / denom
            seq_correct = ((preds == targets) | (~non_pad)).all(dim=1).float().mean()

        metrics["loss"] = float(total_loss.detach().item())
        metrics["cfg_loss"] = float(cfg_loss.detach().item())
        metrics["token_acc"] = float(tok_correct.item())
        metrics["seq_acc"] = float(seq_correct.item())
        return total_loss, metrics

    @torch.no_grad()
    def predict_beam(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
        beam_size: int = 12,
    ) -> dict[str, Any]:
        """Run exact grammar-masked beam search and calibrated auxiliary predictions."""
        path_states, global_ctx = self.encoder(chunk_logsig, global_logsig, boundary_feats)
        beams = self.decoder.beam_search(path_states, global_ctx, beam_size=beam_size)
        aux = self.decoder.forward_aux(path_states, global_ctx)
        return {
            "beams": beams,
            "autonomy_probs": F.softmax(aux["autonomy_logits"].float(), dim=-1),
            "op_flag_probs": torch.sigmoid(aux["op_flag_logits"].float()),
            "extremum_prob": torch.sigmoid(aux["extremum_logit"].float()),
            "switch_density": torch.sigmoid(aux["switch_density"].float()),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Save model configuration, weights, and optional metadata dictionary."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.cfg),
            "state_dict": self.state_dict(),
            "extra": extra if extra is not None else {},
        }
        torch.save(payload, target)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple[HeliumModel, dict[str, Any]]:
        """Load a saved :class:`HeliumModel` checkpoint onto ``device``."""
        return load_checkpoint(path, device=device)


def save_checkpoint(
    model: HeliumModel,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Module-level helper to save a :class:`HeliumModel` checkpoint."""
    model.save_checkpoint(path, extra=extra)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[HeliumModel, dict[str, Any]]:
    """Load a :class:`HeliumModel` and extra metadata dict from ``path``."""
    target = Path(path)
    try:
        payload = torch.load(target, map_location=device, weights_only=True)
    except Exception:
        payload = torch.load(target, map_location=device, weights_only=False)

    cfg = HeliumConfig(**payload["config"])
    model = HeliumModel(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    extra = payload.get("extra", {})
    return model, extra
