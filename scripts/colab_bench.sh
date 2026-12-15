#!/usr/bin/env bash
# Bench models/krypton_two_level_gpu.pt on Colab (all CPU cores of the VM; the bench is CPU work, the GPU idles).
# Run from the repo root:   bash scripts/colab_bench.sh          (L4 VM)
# Output: models/krypton_two_level_gpu_bench.jsonl  (sparse eval split + real PK hidden-dot, ~700 cases)
set -euo pipefail
GPU="${GPU:-L4}"
S=krypton-bench
git archive --format=tar.gz -o /tmp/krypton_src.tgz HEAD
colab new -s "$S" --gpu "$GPU"
trap 'colab stop -s "$S" || true' EXIT
colab upload -s "$S" /tmp/krypton_src.tgz /content/krypton_src.tgz
colab exec -s "$S" --timeout 36000 -f krypton/eval/colab_bench_remote.py
mkdir -p models
colab download -s "$S" /content/out/bench.jsonl models/krypton_two_level_gpu_bench.jsonl
echo "done -> models/krypton_two_level_gpu_bench.jsonl"
