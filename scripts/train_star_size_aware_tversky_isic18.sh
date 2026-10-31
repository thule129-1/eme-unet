#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_star_size_aware_tversky}"
ablation="four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha"

train_loss_variant() {
    local alpha="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --size-aware-tversky-loss \
        --small-lesion-alpha "$alpha" \
        --work-dir "$result_dir"
}

train_loss_variant 0.7 alpha_07
train_loss_variant 0.6 alpha_06
