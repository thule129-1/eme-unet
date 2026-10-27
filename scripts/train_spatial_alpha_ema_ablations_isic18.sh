#!/usr/bin/env bash
# Train the two spatial residual-alpha EMA variants sequentially on ISIC 2018.
# The shared Cg x 8 x 8 prior variant runs first. Completed runs are skipped;
# interrupted runs resume from their latest checkpoint through train.py.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_ega}"

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # This file is written only after selected-checkpoint test evaluation.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

# Shared stage-wise Cg x 8 x 8 prior -> DWConv3x3 -> GELU -> PWConv1x1.
train_model \
    four-group-ema-pw-gelu-dw-residual-shared-spatial-alpha8-ega-v4-channelwise-alpha \
    "four_group_ema_shared_spatial_alpha8_ega_v4_channelwise_alpha"

# Independent channel-spatial Cg x 4 x 4 alpha grid for each EMA group.
train_model \
    four-group-ema-pw-gelu-dw-residual-spatial-alpha4-ega-v4-channelwise-alpha \
    "four_group_ema_spatial_alpha4_ega_v4_channelwise_alpha"
