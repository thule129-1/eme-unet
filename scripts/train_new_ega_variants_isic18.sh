#!/usr/bin/env bash
# Train the three new EGA variants sequentially on ISIC 2018.
# Results are stored under results/ by default. The default train.py loss
# remains the paper-matched BCE + Dice loss with deep supervision.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results}"

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # This file is written after selected-checkpoint test evaluation.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-two-group-mask-q4 \
    "isic18_ema_ega_two_group_mask_q4"

train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-two-group-mask-c2 \
    "isic18_ema_ega_two_group_mask_c2"

train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-e3 \
    "isic18_ema_ega_v4_channelwise_alpha_e3"
