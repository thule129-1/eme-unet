#!/usr/bin/env bash
# Train Star with a 5x5 depthwise local kernel in every residual EMA group.
# All other Star components, including EGA v4, remain unchanged.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_star}"
result_dir="$results_root/star_four_ema_pw_gelu_dw_kernel5_ega_v4_channelwise_alpha"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-four-ema-pw-gelu-dw-kernel5-ega-v4-channelwise-alpha \
    --work-dir "$result_dir"
