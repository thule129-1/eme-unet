#!/usr/bin/env bash
# Train bottleneck variants A and B sequentially on ISIC 2018.
# Completed runs are skipped; interrupted runs resume through train.py.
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

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # train.py writes this only after test evaluation of its selected checkpoint.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    echo "Training $ablation -> $result_dir"
    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

# A: one-group EMA coordinate gates only, with channel-wise residual alpha.
train_model star-bottleneck-ema-one-group-coordinate-only \
    "star_bottleneck_ema_one_group_coordinate_only"

# B: one C->1 pointwise spatial mask, with channel-wise residual alpha.
train_model star-bottleneck-pointwise-spatial-gate \
    "star_bottleneck_pointwise_spatial_gate"
