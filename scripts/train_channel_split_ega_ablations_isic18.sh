#!/usr/bin/env bash
# Train the two channel-split EGA decoder ablations sequentially on ISIC 2018.
# Both runs retain paper GHPA and the original deepest GAB5; only GAB1--GAB4
# are replaced by the selected EGA variant.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_train_test_18}"

train_model() {
    local run_name="$1"
    local ega_flag="$2"
    local result_dir="$results_root/$run_name"

    # This file is written only after final checkpoint selection and test
    # evaluation, so it is safe to use as the completed-run marker.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation original-ghpa \
        --work-dir "$result_dir" \
        "$ega_flag"
}

train_model "original_ghpa_ega_split_sequential_context" \
    --ega-split-sequential-context
train_model "original_ghpa_ega_split_post_cbam_dilation" \
    --ega-split-post-cbam-dilation
