#!/usr/bin/env bash
# Train the five newly added GHPA/GSAB ablations sequentially on ISIC 2018.
# Each run writes to a distinct directory under results_18_off/.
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

    # train.py resumes when this checkpoint exists. Refuse to mix a previous
    # experiment with a new run; remove or rename the directory to rerun it.
    if [[ -e "$result_dir/checkpoints/latest.pth" ]]; then
        echo "Refusing to resume an existing run: $result_dir" >&2
        exit 1
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model input-adaptive-multi-axis-ghpa \
    "results_18_off/input_adaptive_multi_axis_ghpa"
train_model input-adaptive-multi-axis-ghpa-residual-gates \
    "results_18_off/input_adaptive_multi_axis_ghpa_residual_gates"
train_model input-adaptive-multi-axis-ghpa-x1-cross-share \
    "results_18_off/input_adaptive_multi_axis_ghpa_x1_cross_share"
train_model gsab-cross-share-x1-spatial-pool-axial-local-fusion-ln \
    "results_18_off/gsab_cross_share_x1_spatial_pool_axial_local_fusion_ln"
train_model gsab-cross-share-x1-spatial-pool-all-groups \
    "results_18_off/gsab_cross_share_x1_spatial_pool_all_groups"
