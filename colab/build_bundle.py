"""Generate 100% self-contained Colab Pro A100 training script and notebook.

Bundles the exact canonical implementations of:
  - lib/grammar.py
  - src/model/helium/gpu_object.py
  - src/model/helium/gpu_synth.py
  - src/model/helium/encoder.py
  - src/model/helium/decoder.py
  - src/model/helium/net.py
  - src/model/helium/train.py

into:
  - colab/train_helium_a100.py
  - colab/train_helium_a100.ipynb

This guarantees 100% bit-for-bit checkpoint compatibility with
``src.model.helium.net.HeliumModel.load_checkpoint`` and zero repository
cloning or pip installs required on Google Colab Pro (A100).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / "colab"

SOURCE_FILES: tuple[str, ...] = (
    "lib/grammar.py",
    "src/model/helium/gpu_object.py",
    "src/model/helium/gpu_synth.py",
    "src/model/helium/encoder.py",
    "src/model/helium/decoder.py",
    "src/model/helium/net.py",
    "src/model/helium/train.py",
)

HEADER_TEMPLATE = '''#!/usr/bin/env python3
"""Self-contained Google Colab Pro A100 Trainer for Retrofit Helium.

Auto-generated from canonical repo modules (zero external repo imports; requires
only Python 3.10+, NumPy, and PyTorch preinstalled on Colab Pro).

Quickstart (Colab Pro A100 / colab-cli):
    python -u train_helium_a100.py --preset standard --out helium_standard.pt

Presets:
    fast      small  ( 2.4M params), 15,000 steps x 256 (~3.8M curves, ~15 min A100)
    standard  std    (10.8M params), 40,000 steps x 256 (~10.2M curves, ~50 min A100)
    max       large  (23.3M params), 70,000 steps x 384 (~26.9M curves, ~2.3 hr A100)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
'''


def _extract_module_body(path: Path) -> str:
    """Strip module docstring, top-level imports, __all__, and __main__ guard."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src, filename=str(path))

    skip_ranges: list[tuple[int, int]] = []
    for idx, node in enumerate(tree.body):
        # Drop module docstring
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            skip_ranges.append((node.lineno, node.end_lineno or node.lineno))
            continue
        # Drop all top-level imports (consolidated in bundle header)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            skip_ranges.append((node.lineno, node.end_lineno or node.lineno))
            continue
        # Drop module __all__ assignments
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            skip_ranges.append((node.lineno, node.end_lineno or node.lineno))
            continue
        # Drop if __name__ == "__main__" block (re-emitted once at bottom)
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        ):
            skip_ranges.append((node.lineno, node.end_lineno or node.lineno))
            continue

    skip_lines: set[int] = set()
    for lo, hi in skip_ranges:
        skip_lines.update(range(lo, hi + 1))

    kept = [line for lineno, line in enumerate(lines, start=1) if lineno not in skip_lines]
    # Trim leading/trailing blank lines cleanly
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def build_script() -> str:
    """Assemble the complete self-contained ``train_helium_a100.py`` source."""
    parts = [HEADER_TEMPLATE.rstrip()]
    for rel in SOURCE_FILES:
        body = _extract_module_body(ROOT / rel)
        banner = (
            f"\n\n# {'=' * 74}\n"
            f"# Bundled verbatim from {rel}\n"
            f"# {'=' * 74}\n\n"
        )
        parts.append(banner + body)

    parts.append('\n\nif __name__ == "__main__":\n    main()\n')
    return "".join(parts)


def _md_cell(text: str) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str, collapsed: bool = False) -> dict[str, Any]:
    lines = code.splitlines(keepends=True)
    meta: dict[str, Any] = {}
    if collapsed:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": lines,
    }


def build_notebook(script_source: str) -> dict[str, Any]:
    """Assemble a self-contained Colab Pro A100 Jupyter Notebook (nbformat 4)."""
    cells: list[dict[str, Any]] = [
        _md_cell(
            "# Retrofit — Helium A100 Trainer (100% GPU-Native, Self-Contained)\n\n"
            "Trains Retrofit's continuous-time **Log-NCDE + Grammar-Masked CFG** model "
            "(branch `helium`) over all **387** canonical affine-quotiented ASTs in "
            "$G_{\\text{norm}}$, using **100% on-GPU synthetic curve generation**, "
            "**GPU FP64 adaptive positive Analog Object + depth-3 Lyndon Log-Signatures**, "
            "**fused AdamW**, `torch.compile`, and **EMA** — zero CPU DataLoader bottlenecks "
            "and zero repo clone.\n\n"
            "**Recommended Colab Runtime:** `Runtime -> Change runtime type -> A100 GPU` "
            "(High-RAM optional; uses < 6 GB VRAM)."
        ),
        _code_cell(
            "#@title 1. Check GPU, VRAM, TF32 & BF16 Support\n"
            "import torch\n"
            "\n"
            "assert torch.cuda.is_available(), 'No GPU attached! Switch runtime to A100/L4/T4.'\n"
            "name = torch.cuda.get_device_name(0)\n"
            "props = torch.cuda.get_device_properties(0)\n"
            "print(f'GPU: {name} | VRAM: {props.total_memory / 1024**3:.1f} GB')\n"
            "print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}')\n"
            "print(f'BF16 supported: {torch.cuda.is_bf16_supported()}')\n"
            "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader\n"
        ),
        _code_cell(
            "#@title 2. (Optional) Mount Google Drive for Persistent Checkpoints\n"
            "from pathlib import Path\n"
            "\n"
            "MOUNT_DRIVE = True  #@param {type:'boolean'}\n"
            "DRIVE_DIR = '/content/drive/MyDrive/retrofit_helium'  #@param {type:'string'}\n"
            "\n"
            "if MOUNT_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    SAVE_DIR = Path(DRIVE_DIR)\n"
            "else:\n"
            "    SAVE_DIR = Path('/content/helium_out')\n"
            "\n"
            "SAVE_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('Checkpoints will be saved to:', SAVE_DIR)\n"
        ),
        _code_cell(
            "#@title 3. Write Self-Contained `train_helium_a100.py` (Double-click to inspect)\n"
            "%%writefile train_helium_a100.py\n" + script_source,
            collapsed=True,
        ),
        _code_cell(
            "#@title 4. Train Helium on A100 (Auto-Resumes if `_latest.pt` Exists)\n"
            "import subprocess\n"
            "import sys\n"
            "\n"
            "PRESET = 'standard'  #@param ['fast', 'standard', 'max']\n"
            "USE_COMPILE = True  #@param {type:'boolean'}\n"
            "AUTO_RESUME = True  #@param {type:'boolean'}\n"
            "EXTRA_ARGS = ''  #@param {type:'string'}\n"
            "\n"
            "out_pt = SAVE_DIR / f'helium_{PRESET}.pt'\n"
            "latest_pt = SAVE_DIR / f'helium_{PRESET}_latest.pt'\n"
            "\n"
            "cmd = [\n"
            "    sys.executable, '-u', 'train_helium_a100.py',\n"
            "    '--preset', PRESET,\n"
            "    '--out', str(out_pt),\n"
            "    '--compile' if USE_COMPILE else '--no-compile',\n"
            "]\n"
            "if AUTO_RESUME and latest_pt.exists():\n"
            "    print(f'Resuming from existing checkpoint: {latest_pt}')\n"
            "    cmd += ['--resume', str(latest_pt)]\n"
            "if EXTRA_ARGS.strip():\n"
            "    cmd += EXTRA_ARGS.strip().split()\n"
            "\n"
            "print('Running:', ' '.join(cmd))\n"
            "proc = subprocess.Popen(\n"
            "    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True\n"
            ")\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='')\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'Training exited with code {rc}')\n"
        ),
        _code_cell(
            "#@title 5. Inspect Validation Curves & Verify Saved Checkpoint\n"
            "import json\n"
            "\n"
            "import matplotlib.pyplot as plt\n"
            "import torch\n"
            "import train_helium_a100 as th\n"
            "\n"
            "ckpt_path = SAVE_DIR / f'helium_{PRESET}.pt'\n"
            "hist_path = SAVE_DIR / f'helium_{PRESET}_history.json'\n"
            "\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "model, extra = th.load_checkpoint(ckpt_path, device=device)\n"
            "model.eval()\n"
            "print(f'Loaded {ckpt_path} ({model.num_parameters():,} params)')\n"
            "print('Saved val metrics:', json.dumps(extra.get('val_metrics', {}), indent=2))\n"
            "\n"
            "synth = th.GPUSynthGenerator(device=device)\n"
            "raw = synth.sample_batch(8)\n"
            "feats = th.featurize_batch(\n"
            "    raw['t'], raw['y'], raw['mask'], raw['origin_anchored']\n"
            ")\n"
            "pred = model.predict_beam(\n"
            "    feats['chunk_logsig'],\n"
            "    feats['global_logsig'],\n"
            "    feats['boundary_feats'],\n"
            "    beam_size=5,\n"
            ")\n"
            "truths = th._extract_body_tokens(raw['target_tokens'])\n"
            "for i in range(8):\n"
            "    t_str = th.describe_ast(truths[i]).tree\n"
            "    hyps = pred['beams'][i][:3]\n"
            "    top3 = [(th.describe_ast(b).tree, round(p, 3)) for b, p in hyps]\n"
            "    print(f'[{i}] truth={t_str:28s} | top3={top3}')\n"
            "\n"
            "if hist_path.exists():\n"
            "    hist = json.loads(hist_path.read_text())\n"
            "    steps = [h['step'] for h in hist]\n"
            "    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))\n"
            "    axes[0].plot(steps, [h['val_loss'] for h in hist], label='val_loss')\n"
            "    axes[0].plot(steps, [h['val_cfg_loss'] for h in hist], label='val_cfg_loss')\n"
            "    axes[0].set_title('Validation Loss')\n"
            "    axes[0].set_xlabel('Step')\n"
            "    axes[0].legend()\n"
            "    axes[1].plot(steps, [h['val_beam_top1'] for h in hist], label='beam@1')\n"
            "    axes[1].plot(steps, [h['val_beam_top5'] for h in hist], label='beam@5')\n"
            "    axes[1].plot(steps, [h['val_autonomy_acc'] for h in hist], label='autonomy')\n"
            "    axes[1].set_title('Validation Accuracy')\n"
            "    axes[1].set_xlabel('Step')\n"
            "    axes[1].set_ylim(0, 1.02)\n"
            "    axes[1].legend()\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
        ),
        _code_cell(
            "#@title 6. (Optional) Direct Browser Download of Best Checkpoint\n"
            "DOWNLOAD_TO_BROWSER = False  #@param {type:'boolean'}\n"
            "if DOWNLOAD_TO_BROWSER:\n"
            "    from google.colab import files\n"
            "    files.download(str(SAVE_DIR / f'helium_{PRESET}.pt'))\n"
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "name": "train_helium_a100.ipynb",
                "provenance": [],
                "gpuType": "A100",
                "machine_shape": "hm",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    script_src = build_script()
    py_path = COLAB_DIR / "train_helium_a100.py"
    py_path.write_text(script_src, encoding="utf-8")

    nb = build_notebook(script_src)
    nb_path = COLAB_DIR / "train_helium_a100.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {py_path} ({len(script_src):,} bytes)")
    print(f"Wrote {nb_path} ({nb_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
