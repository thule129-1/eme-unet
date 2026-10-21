#!/usr/bin/env bash
# Train the six cross-share / tri-dilated GHPA ablations on ISIC 2018.
# Each run writes to a separate directory under results_18_off/.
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

    # A completed run already has its final per-image test metrics. For an
    # incomplete run, train.py can resume from its latest checkpoint.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-cross-share-pointwise-first \
    "results_18_off/gsab_cross_share_pointwise_first"
train_model tridilated-dualpool-sigmoid-cross-share-pointwise-first \
    "results_18_off/isic18_tridilated_dualpool_sigmoid_cross_share_pointwise_first"
train_model tridilated-dualpool-sigmoid-first-cross-share-pointwise-first \
    "results_18_off/isic18_tridilated_dualpool_sigmoid_first_cross_share_pointwise_first"
train_model tridilated-dualpool-sigmoid-cross-share-pointwise-first-encoder4-only \
    "results_18_off/isic18_tridilated_dualpool_sigmoid_cross_share_pointwise_first_encoder4_only"
train_model tridilated-dualpool-sigmoid-z4-router \
    "results_18_off/isic18_tridilated_dualpool_sigmoid_z4_router"
train_model tridilated-dualpool-sigmoid-z4-router-cross-share-pointwise-first \
    "results_18_off/isic18_tridilated_dualpool_sigmoid_z4_router_cross_share_pointwise_first"
