"""Safe checkpoint persistence for trained ObjectMoE weights."""

from pathlib import Path

import torch

from retrofit.ml.moe import ObjectMoE


def save_moe(
    model: ObjectMoE,
    path: str | Path,
    metrics: dict[str, float] | None = None,
) -> Path:
    """Save ObjectMoE weights, dynamic object_names, and metrics safely."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "object_names": list(model.object_names),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": dict(metrics) if metrics is not None else {},
    }
    torch.save(payload, out)
    return out


def load_moe(
    path: str | Path,
    *,
    map_location: str = "cpu",
) -> tuple[ObjectMoE, dict[str, float]]:
    """Restore an ObjectMoE checkpoint with weights_only=True safety."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    object_names = tuple(str(name) for name in payload["object_names"])
    model = ObjectMoE(object_names)
    model.load_state_dict(payload["state_dict"])
    model.to(map_location)
    model.eval()
    raw_metrics = payload.get("metrics", {})
    metrics = {str(k): float(v) for k, v in raw_metrics.items()}
    return model, metrics
