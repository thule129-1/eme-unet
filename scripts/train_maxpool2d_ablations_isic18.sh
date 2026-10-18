#!/usr/bin/env bash
# Train the fixed-window MaxPool2d GSAB ablations sequentially on ISIC 2018.
# Each experiment writes to a distinct directory under results_train_test_18/.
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

    # A latest checkpoint is written after every epoch. Only final per-image
    # test metrics prove the run reached checkpoint selection and evaluation.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-cross-share-x1-spatial-maxpool2d-321 \
    "results_train_test_18/gsab_cross_share_x1_spatial_maxpool2d_321"
train_model gsab-cross-share-x1-spatial-avgpool2d-321 \
    "results_train_test_18/gsab_cross_share_x1_spatial_avgpool2d_321"
train_model gsab-cross-share-x1-spatial-avgpool2d-321-learnable-scale \
    "results_train_test_18/gsab_cross_share_x1_spatial_avgpool2d_321_learnable_scale"
train_model gsab-cross-share-x1-spatial-avg-maxpool2d-ln-fusion-321 \
    "results_train_test_18/gsab_cross_share_x1_spatial_avg_maxpool2d_ln_fusion_321"
train_model gsab-cross-share-x1-spatial-maxpool2d-321-axial357 \
    "results_train_test_18/gsab_cross_share_x1_spatial_maxpool2d_321_axial357"
train_model gsab-cross-share-x1-spatial-maxpool2d-221 \
    "results_train_test_18/gsab_cross_share_x1_spatial_maxpool2d_221"
train_model gsab-cross-share-x123-spatial-maxpool2d-221 \
    "results_train_test_18/gsab_cross_share_x123_spatial_maxpool2d_221"
train_model gsab-cross-share-fusion-bottleneck-maxpool2d-321 \
    "results_train_test_18/gsab_cross_share_fusion_bottleneck_maxpool2d_321"
