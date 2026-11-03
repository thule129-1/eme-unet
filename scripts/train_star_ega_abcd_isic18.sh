#!/usr/bin/env bash
# Train EGA variants A -> B -> C -> D sequentially on ISIC 2018.
# Extra train.py arguments are applied identically to all four runs.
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

    # train.py writes this only after selected-checkpoint test evaluation.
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

# A: higher-encoder cue replaces PW(decoder); ordinary EGA-v4 mask head.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-mask \
    "four_group_ema_ega_v4_channelwise_alpha_variant_a_high_encoder_mask"

# B: ordinary decoder cue; full-width PW -> GELU -> Conv3x3 mask head.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-width-mask \
    "four_group_ema_ega_v4_channelwise_alpha_variant_b_full_width_mask"

# C: higher-encoder cue plus B's full-width mask head.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-full-width-mask \
    "four_group_ema_ega_v4_channelwise_alpha_variant_c_high_encoder_full_width_mask"

# D: full-width pointwise decoder cue, then ordinary-width mask fusion.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-full-decoder-cue-mask \
    "four_group_ema_ega_v4_channelwise_alpha_variant_d_full_decoder_cue_mask"
