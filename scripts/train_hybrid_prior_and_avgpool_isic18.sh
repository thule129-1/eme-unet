#!/usr/bin/env bash
# Train the hybrid AvgPool-prior GSAB variant and its AvgPool-321 baseline on
# ISIC 2018. Completed runs are left untouched; interrupted runs resume from
# train.py's latest checkpoint.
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

    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-cross-share-hybrid-avgpool-prior-321 \
    "results/gsab_cross_share_hybrid_avgpool_prior_321_newLN"
train_model gsab-cross-share-x1-spatial-avgpool2d-321 \
    "results/gsab_cross_share_x1_spatial_avgpool2d_321"
