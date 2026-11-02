#!/usr/bin/env bash
# AULUNet-style Residual Global Fusion at t6 (H/32), retaining the residual
# four-group EMA + EGA-v4 channel-wise-alpha base and its BCE + Dice loss.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="${RESULTS_DIR:-results_18_ega/star_bottleneck_rgf}"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-bottleneck-rgf \
    --work-dir "$result_dir"
