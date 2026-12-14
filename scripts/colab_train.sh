#!/usr/bin/env bash
# Train two-level krypton on a Colab GPU with the Colab CLI (pip install google-colab-cli; Linux/macOS only).
# Run from the repo root:   bash scripts/colab_train.sh            (A100)
#                           GPU=L4 bash scripts/colab_train.sh     (cheaper)
# First run opens a browser for your Google login. Check credits first with:  colab usage
set -euo pipefail
GPU="${GPU:-A100}"
S=krypton
git archive --format=tar.gz -o /tmp/krypton_src.tgz HEAD
colab new -s "$S" --gpu "$GPU"
trap 'colab stop -s "$S" || true' EXIT          # always give the VM back, even if something fails
colab upload -s "$S" /tmp/krypton_src.tgz /content/krypton_src.tgz
colab exec -s "$S" --timeout 36000 -f krypton/train/colab_remote.py
mkdir -p models
for f in krypton_two_level.pt krypton_two_level.json krypton_two_level.log; do
  colab download -s "$S" "/content/out/$f" "models/${f/two_level/two_level_gpu}"
done
echo "done -> models/krypton_two_level_gpu.pt (+ .json, .log)"
