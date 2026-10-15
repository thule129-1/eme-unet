#!/usr/bin/env bash
# Train the five new MaxPool GSAB ablations sequentially on ISIC 2018.
# Every experiment writes to its own directory under results_18_off/.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

train_model() {
    local ablation="$1"
    local result_dir="$2"

    # A checkpoint means this directory belongs to an existing experiment.
    # Refuse to resume it accidentally; rename or remove it to rerun.
    if [[ -e "$result_dir/checkpoints/latest.pth" ]]; then
        echo "Refusing to resume an existing run: $result_dir" >&2
        exit 1
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-cross-share-group-weighted-maxpool-fusion \
    "results_18_off/gsab_cross_share_group_weighted_maxpool_fusion"
train_model gsab-cross-share-fusion-bottleneck-maxpool \
    "results_18_off/gsab_cross_share_fusion_bottleneck_maxpool"
train_model gsab-cross-share-x1-spatial-maxpool-local-fusion-ln \
    "results_18_off/gsab_cross_share_x1_spatial_maxpool_local_fusion_ln"
train_model gsab-cross-share-x1-spatial-maxpool-axial-weighted-sum-ln \
    "results_18_off/gsab_cross_share_x1_spatial_maxpool_axial_weighted_sum_ln"
train_model gsab-cross-share-x1-spatial-maxpool-lowrank \
    "results_18_off/gsab_cross_share_x1_spatial_maxpool_lowrank"
