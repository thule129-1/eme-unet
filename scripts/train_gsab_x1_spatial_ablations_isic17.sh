#!/usr/bin/env bash
# Train GSAB and seven spatial-pooling ablations on ISIC 2017.
# Each run writes to a separate directory under results_p2_17/.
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

    # A checkpoint would cause train.py to resume rather than create a fresh
    # run, so stop here instead of silently mixing experiments.
    if [[ -e "$result_dir/checkpoints/latest.pth" ]]; then
        echo "Refusing to resume an existing run: $result_dir" >&2
        echo "Choose a new result directory or move the old run first." >&2
        exit 1
    fi

    "$python_bin" train.py \
        --dataset isic17 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab "results_p2_17/gsab"
train_model gsab-cross-share-x1-spatial-pool \
    "results_p2_17/gsab-cross-share-x1-spatial-pool"
train_model gsab-self-prior-plus-feature-plus-sigmoid-cross-share \
    "results_p2_17/gsab-self-prior-plus-feature-plus-sigmoid-cross-share"
train_model gsab-self-prior-plus-feature-plus-cross-share \
    "results_p2_17/gsab-self-prior-plus-feature-plus-cross-share"
train_model gsab-cross-share-x123-spatial-only \
    "results_p2_17/gsab-cross-share-x123-spatial-only"
train_model gsab-self-prior-plus-feature \
    "results_p2_17/gsab-self-prior-plus-feature"
train_model gsab-cross-share-x1-spatial-pool-sigmoid-no-alpha \
    "results_p2_17/gsab-cross-share-x1-spatial-pool-sigmoid-no-alpha"
train_model gsab-cross-share-x1-spatial-pool-sigmoid-alpha \
    "results_p2_17/gsab-cross-share-x1-spatial-pool-sigmoid-alpha"
