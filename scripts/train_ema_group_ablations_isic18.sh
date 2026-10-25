#!/usr/bin/env bash
# Train the four EMA grouping/dilation ablations sequentially on ISIC 2018.
# Completed runs are skipped; interrupted runs resume from latest.pth.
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

train_model ema-4-groups-dialated-1257 \
    "results_18_ega/ema_4_groups_dialated_1257"
train_model ema-4-groups-dialted-1257-1122 \
    "results_18_ega/ema_4_groups_dialted_1257_1122"
train_model ema-8-groups \
    "results_18_ega/ema_8_groups"
train_model ema-4-groups-8-groups-at-deepest-stage \
    "results_18_ega/ema_4_groups_8_groups_at_deepest_stage"
