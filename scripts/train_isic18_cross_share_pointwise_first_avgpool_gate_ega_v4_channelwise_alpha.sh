#!/usr/bin/env bash
# Train pointwise-first cross-share followed by a whole-feature AvgPool/DWConv
# residual gate and EGA v4 with independent channel-wise alpha on ISIC 2018.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="results_18_off/isic18_cross_share_pointwise_first_avgpool_gate_ega_v4_channelwise_alpha"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation cross-share-pointwise-first-avgpool-gate-ega-v4-channelwise-alpha \
    --work-dir "$result_dir"
