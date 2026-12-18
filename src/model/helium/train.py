"""A100-optimized 100% GPU-on-the-fly trainer for HeliumModel.

Zero CPU DataLoader bottlenecks: synthetic curves across all 387 canonical
``G_norm`` ASTs are generated directly on the GPU via :class:`GPUSynthGenerator`,
lifted to the continuous positive Analog Object + depth-3 Lyndon log-signatures
on the GPU via :func:`featurize_batch` (A100 FP64 Tensor Cores for biharmonic
conditioning), and fed directly into :class:`HeliumModel` under ``bf16``
autocast, TF32 matmuls, fused ``AdamW``, optional ``torch.compile``, and EMA.

Usage
-----
    python -m src.model.helium.train --preset standard --out models/helium_standard.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from lib.grammar import BOS, EOS, PAD
from src.model.helium.gpu_object import MESH_M, N_CHUNKS, featurize_batch
from src.model.helium.gpu_synth import GPUSynthGenerator
from src.model.helium.net import HeliumConfig, HeliumModel

TRAIN_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "model_size": "small",
        "steps": 15_000,
        "batch_size": 256,
        "gen_chunk_size": 256,
        "lr": 8e-4,
        "min_lr": 2e-5,
        "warmup_steps": 600,
        "weight_decay": 1e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.998,
        "eval_every": 1_000,
        "save_every": 2_500,
        "log_every": 100,
        "val_samples": 1_024,
        "val_beam_size": 8,
    },
    "standard": {
        "model_size": "standard",
        "steps": 40_000,
        "batch_size": 256,
        "gen_chunk_size": 256,
        "lr": 5e-4,
        "min_lr": 1e-5,
        "warmup_steps": 1_500,
        "weight_decay": 1.5e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.999,
        "eval_every": 2_000,
        "save_every": 5_000,
        "log_every": 200,
        "val_samples": 2_048,
        "val_beam_size": 8,
    },
    "max": {
        "model_size": "large",
        "steps": 70_000,
        "batch_size": 384,
        "gen_chunk_size": 192,
        "lr": 4e-4,
        "min_lr": 8e-6,
        "warmup_steps": 2_500,
        "weight_decay": 2e-2,
        "label_smoothing": 0.03,
        "ema_decay": 0.9992,
        "eval_every": 2_500,
        "save_every": 5_000,
        "log_every": 250,
        "val_samples": 2_048,
        "val_beam_size": 8,
    },
}


@dataclass
class TrainConfig:
    """Complete training hyperparameter configuration."""

    preset: str = "standard"
    model_size: str = "standard"
    steps: int = 40_000
    batch_size: int = 256
    gen_chunk_size: int = 256
    lr: float = 5e-4
    min_lr: float = 1e-5
    warmup_steps: int = 1_500
    weight_decay: float = 1.5e-2
    grad_clip: float = 1.0
    label_smoothing: float = 0.03
    ema_decay: float = 0.999
    eval_every: int = 2_000
    save_every: int = 5_000
    log_every: int = 200
    val_samples: int = 2_048
    val_beam_size: int = 8
    mesh_m: int = MESH_M
    n_chunks: int = N_CHUNKS
    seed: int = 42
    use_compile: bool = True
    use_amp: bool = True
    random_scale: bool = False
    out: str = "models/helium_standard.pt"
    resume: str | None = None
    device: str = "auto"

    @classmethod
    def from_preset(cls, name: str = "standard", **overrides: Any) -> TrainConfig:
        if name not in TRAIN_PRESETS:
            raise ValueError(
                f"Unknown training preset {name!r}. Choose from {tuple(TRAIN_PRESETS)}."
            )
        kwargs: dict[str, Any] = {"preset": name, **TRAIN_PRESETS[name]}
        kwargs["out"] = f"models/helium_{name}.pt"
        for key, val in overrides.items():
            if val is not None:
                kwargs[key] = val
        return cls(**kwargs)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _configure_cuda_perf(device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Enable TF32 and return ``(amp_dtype, use_grad_scaler)`` for the target device."""
    if device.type != "cuda":
        return None, False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _unwrap_model(model: nn.Module) -> HeliumModel:
    """Strip ``torch.compile`` wrapper if present so checkpoints never contain ``_orig_mod.``."""
    raw = getattr(model, "_orig_mod", model)
    assert isinstance(raw, HeliumModel)
    return raw


def _build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Build AdamW (fused on CUDA) excluding norms, biases, and 1D scales from weight decay."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "log_scale" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine annealing down to ``cfg.min_lr``."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    denom = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, float(step - cfg.warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def _extract_body_tokens(target_tokens: torch.Tensor) -> list[tuple[int, ...]]:
    """Strip BOS/EOS/PAD from ``[B, MAX_SEQ_LEN]`` target sequences into canonical body tuples."""
    rows = target_tokens.detach().cpu().tolist()
    bodies: list[tuple[int, ...]] = []
    for row in rows:
        body: list[int] = []
        for tok in row:
            if tok == BOS:
                continue
            if tok in (EOS, PAD):
                break
            body.append(int(tok))
        bodies.append(tuple(body))
    return bodies


@torch.no_grad()
def _sample_and_featurize(
    synth: GPUSynthGenerator,
    batch_size: int,
    *,
    gen_chunk_size: int,
    mesh_m: int,
    n_chunks: int,
    random_scale: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Generate and featurize ``batch_size`` curves strictly on ``synth.device``."""
    chunk = max(1, min(int(gen_chunk_size), int(batch_size)))
    if chunk >= batch_size:
        raw = synth.sample_batch(batch_size, random_scale=random_scale, generator=generator)
        feats = featurize_batch(
            raw["t"],
            raw["y"],
            raw["mask"],
            raw["origin_anchored"],
            m=mesh_m,
            n_chunks=n_chunks,
        )
        return {
            "chunk_logsig": feats["chunk_logsig"],
            "global_logsig": feats["global_logsig"],
            "boundary_feats": feats["boundary_feats"],
            "target_tokens": raw["target_tokens"],
            "autonomy_idx": raw["autonomy_idx"],
            "op_flags": raw["op_flags"],
            "has_extremum": raw["has_extremum"],
        }

    parts: dict[str, list[torch.Tensor]] = {
        "chunk_logsig": [],
        "global_logsig": [],
        "boundary_feats": [],
        "target_tokens": [],
        "autonomy_idx": [],
        "op_flags": [],
        "has_extremum": [],
    }
    remaining = int(batch_size)
    while remaining > 0:
        cur = min(chunk, remaining)
        raw = synth.sample_batch(cur, random_scale=random_scale, generator=generator)
        feats = featurize_batch(
            raw["t"],
            raw["y"],
            raw["mask"],
            raw["origin_anchored"],
            m=mesh_m,
            n_chunks=n_chunks,
        )
        parts["chunk_logsig"].append(feats["chunk_logsig"])
        parts["global_logsig"].append(feats["global_logsig"])
        parts["boundary_feats"].append(feats["boundary_feats"])
        parts["target_tokens"].append(raw["target_tokens"])
        parts["autonomy_idx"].append(raw["autonomy_idx"])
        parts["op_flags"].append(raw["op_flags"])
        parts["has_extremum"].append(raw["has_extremum"])
        remaining -= cur

    return {k: torch.cat(v, dim=0) for k, v in parts.items()}


@torch.no_grad()
def _update_ema(ema_model: HeliumModel, live_model: HeliumModel, decay: float, step: int) -> None:
    """Update EMA weights in-place using warmup-adjusted decay."""
    eff_decay = min(decay, float(1 + step) / float(10 + step))
    for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters(), strict=True):
        p_ema.mul_(eff_decay).add_(p_live.detach(), alpha=1.0 - eff_decay)
    for b_ema, b_live in zip(ema_model.buffers(), live_model.buffers(), strict=True):
        b_ema.copy_(b_live)


@torch.no_grad()
def evaluate_validation(
    model: HeliumModel,
    val_data: dict[str, torch.Tensor],
    val_bodies: list[tuple[int, ...]],
    *,
    eval_batch_size: int = 256,
    beam_size: int = 8,
    amp_dtype: torch.dtype | None = None,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate teacher-forced losses + exact autoregressive beam Top-1/Top-5 + aux metrics."""
    was_training = model.training
    model.eval()

    total_n = int(val_data["target_tokens"].shape[0])
    loss_sum = 0.0
    cfg_loss_sum = 0.0
    tok_acc_sum = 0.0
    seq_acc_sum = 0.0
    aut_acc_sum = 0.0
    ext_acc_sum = 0.0
    tp = 0.0
    fp = 0.0
    fn = 0.0
    beam_top1_hits = 0
    beam_top5_hits = 0

    for start in range(0, total_n, eval_batch_size):
        end = min(total_n, start + eval_batch_size)
        sub = {k: v[start:end] for k, v in val_data.items()}
        bsz = end - start

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            out = model(
                sub["chunk_logsig"],
                sub["global_logsig"],
                sub["boundary_feats"],
                target_tokens=sub["target_tokens"],
            )
            _, metrics = model.compute_loss(out, sub, label_smoothing=0.0)
            pred_beam = model.predict_beam(
                sub["chunk_logsig"],
                sub["global_logsig"],
                sub["boundary_feats"],
                beam_size=beam_size,
            )

        loss_sum += metrics["loss"] * bsz
        cfg_loss_sum += metrics["cfg_loss"] * bsz
        tok_acc_sum += metrics["token_acc"] * bsz
        seq_acc_sum += metrics["seq_acc"] * bsz
        aut_acc_sum += metrics.get("autonomy_acc", 0.0) * bsz
        ext_acc_sum += metrics.get("extremum_acc", 0.0) * bsz

        op_pred = out["op_flag_logits"] > 0.0  # type: ignore[operator]
        op_true = sub["op_flags"] > 0.5
        tp += float((op_pred & op_true).sum().item())
        fp += float((op_pred & (~op_true)).sum().item())
        fn += float(((~op_pred) & op_true).sum().item())

        for i, hyps in enumerate(pred_beam["beams"]):
            truth = val_bodies[start + i]
            top_bodies = [body for body, _ in hyps[:5]]
            if top_bodies and top_bodies[0] == truth:
                beam_top1_hits += 1
            if truth in top_bodies:
                beam_top5_hits += 1

    if was_training:
        model.train()

    f1_denom = 2.0 * tp + fp + fn
    op_f1 = (2.0 * tp / f1_denom) if f1_denom > 0.0 else 0.0
    denom = float(max(1, total_n))
    return {
        "val_loss": loss_sum / denom,
        "val_cfg_loss": cfg_loss_sum / denom,
        "val_token_acc": tok_acc_sum / denom,
        "val_seq_acc": seq_acc_sum / denom,
        "val_beam_top1": float(beam_top1_hits) / denom,
        "val_beam_top5": float(beam_top5_hits) / denom,
        "val_autonomy_acc": aut_acc_sum / denom,
        "val_op_flags_f1": op_f1,
        "val_extremum_acc": ext_acc_sum / denom,
    }


def _save_resume_state(
    path: Path,
    *,
    live_model: HeliumModel,
    ema_model: HeliumModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_top1: float,
    best_loss: float,
    train_cfg: TrainConfig,
    history: list[dict[str, Any]],
) -> None:
    """Save full resumable training state alongside inference checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(live_model.cfg),
            "train_config": asdict(train_cfg),
            "step": step,
            "best_top1": best_top1,
            "best_loss": best_loss,
            "model_state_dict": live_model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
        },
        path,
    )


def train_helium(cfg: TrainConfig) -> dict[str, Any]:
    """Run full GPU-native training loop and save the best EMA inference checkpoint."""
    device = _resolve_device(cfg.device)
    amp_dtype, use_scaler = (
        _configure_cuda_perf(device) if cfg.use_amp else (None, False)
    )

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model_cfg = HeliumConfig.from_preset(cfg.model_size, n_chunks=cfg.n_chunks)
    live_model = HeliumModel(model_cfg).to(device)
    ema_model = copy.deepcopy(live_model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = _build_optimizer(live_model, cfg.lr, cfg.weight_decay, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_top1 = -1.0
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    if cfg.resume:
        resume_path = Path(cfg.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            live_model.load_state_dict(ckpt["model_state_dict"])
            ema_model.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt.get("step", 0))
            best_top1 = float(ckpt.get("best_top1", -1.0))
            best_loss = float(ckpt.get("best_loss", float("inf")))
            history = list(ckpt.get("history", []))
        elif "state_dict" in ckpt:
            live_model.load_state_dict(ckpt["state_dict"])
            ema_model.load_state_dict(ckpt["state_dict"])
        print(f"[resume] Loaded {resume_path} at step {start_step} (best_top1={best_top1:.4f})")

    train_model: nn.Module = live_model
    compiled = False
    if cfg.use_compile and device.type == "cuda":
        try:
            train_model = torch.compile(live_model, mode="default")
            compiled = True
        except Exception as exc:
            print(f"[warn] torch.compile skipped ({exc}); continuing in eager mode.")

    synth = GPUSynthGenerator(device=device)
    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(cfg.seed + start_step * 7919)

    val_gen = torch.Generator(device=device)
    val_gen.manual_seed(cfg.seed + 999_983)

    print(
        f"[helium] device={device} | preset={cfg.preset} | model={cfg.model_size} "
        f"({live_model.num_parameters():,} params) | steps={cfg.steps} | "
        f"batch={cfg.batch_size} | amp={amp_dtype} | compile={compiled}"
    )

    t_val_build = time.perf_counter()
    val_data = _sample_and_featurize(
        synth,
        cfg.val_samples,
        gen_chunk_size=cfg.gen_chunk_size,
        mesh_m=cfg.mesh_m,
        n_chunks=cfg.n_chunks,
        random_scale=cfg.random_scale,
        generator=val_gen,
    )
    val_bodies = _extract_body_tokens(val_data["target_tokens"])
    print(
        f"[val] Cached {cfg.val_samples} GPU validation curves in "
        f"{time.perf_counter() - t_val_build:.2f}s"
    )

    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = out_path.with_name(f"{out_path.stem}_latest{out_path.suffix}")
    history_path = out_path.with_name(f"{out_path.stem}_history.json")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_model.train()
    t0 = time.perf_counter()
    window_t0 = t0
    window_steps = 0
    running = {
        "loss": 0.0,
        "cfg_loss": 0.0,
        "token_acc": 0.0,
        "seq_acc": 0.0,
        "autonomy_acc": 0.0,
    }
    last_val: dict[str, float] = {}

    for step in range(start_step + 1, cfg.steps + 1):
        lr_now = _cosine_lr(step - 1, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        batch = _sample_and_featurize(
            synth,
            cfg.batch_size,
            gen_chunk_size=cfg.gen_chunk_size,
            mesh_m=cfg.mesh_m,
            n_chunks=cfg.n_chunks,
            random_scale=cfg.random_scale,
            generator=train_gen,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            out = train_model(
                batch["chunk_logsig"],
                batch["global_logsig"],
                batch["boundary_feats"],
                target_tokens=batch["target_tokens"],
            )
            loss, metrics = live_model.compute_loss(
                out,
                batch,
                label_smoothing=cfg.label_smoothing,
            )

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(live_model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(live_model.parameters(), cfg.grad_clip)
            optimizer.step()

        _update_ema(ema_model, _unwrap_model(train_model), cfg.ema_decay, step)

        window_steps += 1
        for key in running:
            running[key] += metrics.get(key, 0.0)

        should_log = (step % cfg.log_every == 0) or (step == 1) or (step == cfg.steps)
        if should_log:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - window_t0)
            steps_per_s = window_steps / dt
            curves_per_s = steps_per_s * cfg.batch_size
            eta_min = (cfg.steps - step) / max(1e-6, steps_per_s) / 60.0
            vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            inv = 1.0 / max(1, window_steps)
            print(
                f"step {step:6d}/{cfg.steps} | lr={lr_now:.2e} | "
                f"loss={running['loss'] * inv:.4f} (cfg={running['cfg_loss'] * inv:.4f}) | "
                f"tok={running['token_acc'] * inv:.3f} seq={running['seq_acc'] * inv:.3f} "
                f"aut={running['autonomy_acc'] * inv:.3f} | "
                f"{curves_per_s:7.0f} curves/s | vram={vram_gb:.2f}GB | eta={eta_min:.1f}m",
                flush=True,
            )
            window_t0 = time.perf_counter()
            window_steps = 0
            for key in running:
                running[key] = 0.0

        should_eval = (step % cfg.eval_every == 0) or (step == cfg.steps)
        if should_eval:
            last_val = evaluate_validation(
                ema_model,
                val_data,
                val_bodies,
                eval_batch_size=min(256, cfg.val_samples),
                beam_size=cfg.val_beam_size,
                amp_dtype=amp_dtype,
                device=device,
            )
            rec = {"step": step, "lr": lr_now, **last_val}
            history.append(rec)
            print(
                f"  [VAL step {step}] loss={last_val['val_loss']:.4f} | "
                f"beam@1={last_val['val_beam_top1']:.4f} "
                f"beam@5={last_val['val_beam_top5']:.4f} | "
                f"tok={last_val['val_token_acc']:.4f} "
                f"aut={last_val['val_autonomy_acc']:.4f} "
                f"opF1={last_val['val_op_flags_f1']:.4f} "
                f"ext={last_val['val_extremum_acc']:.4f}",
                flush=True,
            )

            improved = (last_val["val_beam_top1"] > best_top1) or (
                last_val["val_beam_top1"] == best_top1 and last_val["val_loss"] < best_loss
            )
            if improved:
                best_top1 = last_val["val_beam_top1"]
                best_loss = last_val["val_loss"]
                ema_model.save_checkpoint(
                    out_path,
                    extra={
                        "step": step,
                        "preset": cfg.preset,
                        "model_size": cfg.model_size,
                        "val_metrics": last_val,
                        "train_config": asdict(cfg),
                    },
                )
                print(
                    f"  [SAVE BEST] -> {out_path} "
                    f"(beam@1={best_top1:.4f}, val_loss={best_loss:.4f})",
                    flush=True,
                )

            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if (step % cfg.save_every == 0) or (step == cfg.steps):
            _save_resume_state(
                latest_path,
                live_model=_unwrap_model(train_model),
                ema_model=ema_model,
                optimizer=optimizer,
                step=step,
                best_top1=best_top1,
                best_loss=best_loss,
                train_cfg=cfg,
                history=history,
            )

    if not out_path.exists():
        ema_model.save_checkpoint(
            out_path,
            extra={
                "step": cfg.steps,
                "preset": cfg.preset,
                "model_size": cfg.model_size,
                "val_metrics": last_val,
                "train_config": asdict(cfg),
            },
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "out": str(out_path),
        "latest": str(latest_path),
        "history": str(history_path),
        "steps": cfg.steps,
        "elapsed_s": elapsed,
        "best_val_beam_top1": best_top1,
        "best_val_loss": best_loss,
        "last_val": last_val,
    }
    print(
        f"[done] Trained {cfg.steps} steps in {elapsed / 60.0:.2f}m | "
        f"best beam@1={best_top1:.4f} | checkpoint={out_path}"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train HeliumModel 100% on-GPU.")
    ap.add_argument("--preset", choices=tuple(TRAIN_PRESETS), default="standard")
    ap.add_argument("--model-size", choices=("small", "standard", "large"), default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--gen-chunk-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--val-samples", type=int, default=None)
    ap.add_argument("--val-beam-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--random-scale", action="store_true")
    ap.add_argument("--compile", dest="use_compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.add_argument("--amp", dest="use_amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="use_amp", action="store_false")
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig.from_preset(
        args.preset,
        model_size=args.model_size,
        steps=args.steps,
        batch_size=args.batch_size,
        gen_chunk_size=args.gen_chunk_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_every=args.log_every,
        val_samples=args.val_samples,
        val_beam_size=args.val_beam_size,
        seed=args.seed,
        out=args.out,
        resume=args.resume,
        device=args.device,
        random_scale=args.random_scale,
        use_compile=args.use_compile,
        use_amp=args.use_amp,
    )
    return train_helium(cfg)


if __name__ == "__main__":
    main()
