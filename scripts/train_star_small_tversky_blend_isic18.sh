#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

blend_weight="${BLEND_WEIGHT:-0.25}"
result_dir="${RESULTS_DIR:-results_18_star_small_tversky_blend_lambda_${blend_weight/./}}"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha \
    --small-lesion-tversky-blend \
    --small-lesion-tversky-blend-weight "$blend_weight" \
    --work-dir "$result_dir"
