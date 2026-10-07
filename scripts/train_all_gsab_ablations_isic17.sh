#!/usr/bin/env bash
# Train four GSAB ablations on ISIC 2017.
# Results are kept in stable, model-specific directories under results_17_2/.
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

    "$python_bin" train.py \
        --dataset isic17 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-feature-only "results_17_2/gsab-feature-only"
train_model gsab-cross-feature-gate-shared-projection "results_17_2/gsab-cross-share"
train_model gsab-cross-share-postmix "results_17_2/gsab-cross-share-postmix"
train_model gsab-cross-share-local-postmix "results_17_2/gsab-cross-share-local-postmix"
