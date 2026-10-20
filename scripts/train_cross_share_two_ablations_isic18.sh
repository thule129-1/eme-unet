#!/usr/bin/env bash
# Train the original shared cross-share and the 3/7/11 axial-kernel variant
# on ISIC2018. Both runs change GHPA only and retain the paper GAB/decoder.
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

train_model gsab-cross-feature-gate-shared-projection \
    "results_18_off/gsab_cross_share_only"
train_model gsab-cross-share-axial-3711 \
    "results_18_off/gsab_cross_share_axial_3711"
