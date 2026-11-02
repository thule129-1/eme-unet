#!/usr/bin/env bash
# Isolate one CBAM-style channel-attention residual at t6 (the H/32
# bottleneck) on top of the residual four-group EMA + EGA-v4 baseline.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="${RESULTS_DIR:-results_18_ega/star_bottleneck_channel_attn}"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-bottleneck-channel-attn \
    --work-dir "$result_dir"
