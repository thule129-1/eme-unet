#!/usr/bin/env bash
# Train the two raw-high-encoder EGA mask ablations sequentially on ISIC 2018.
# By default this keeps train.py's paper-matched BCE + Dice objective. Append
# any train.py options (for example, --four-group-tversky-loss) to apply the
# same loss/configuration choice to both runs.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_star}"
extra_args=("$@")

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # Written after selected-checkpoint test evaluation completes.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir" \
        "${extra_args[@]}"
}

train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-mask \
    "four_group_ema_ega_v4_channelwise_alpha_high_encoder_mask"

train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-plus-decoder-mask \
    "four_group_ema_ega_v4_channelwise_alpha_high_encoder_plus_decoder_mask"
