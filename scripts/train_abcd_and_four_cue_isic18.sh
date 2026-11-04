#!/usr/bin/env bash
# Train dual-context EGA ablations A--D and the four-cue comparison on ISIC18.
# The default objective remains train.py's BCE + Dice with deep supervision.
# Extra train.py flags passed to this script are forwarded to every run.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_star}"
extra_args=("$@")

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # Written after the selected checkpoint has completed test evaluation.
    # An interrupted run has no CSV and is resumed by train.py via latest.pth.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    echo "Training: $run_name"
    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir" \
        "${extra_args[@]}"
}

# A: static channel-wise mask mixture, initialized 80% STAR / 20% Variant C.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dual-context-mask-mixer \
    "a_dual_context_mask_mixer"

# B: image-adaptive channel-wise probability-mask mixture.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dynamic-dual-context-mask-mixer \
    "b_dynamic_dual_context_mask_mixer"

# C: B's dynamic route with fusion in mask-logit space.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-dynamic-logit-dual-context-mask-mixer \
    "c_dynamic_logit_mask_mixer"

# D: B's dynamic route with separate decoder/high-encoder value experts.
train_model \
    four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-separate-value-dual-context-mask-mixer \
    "d_separate_value_mixer"

# Existing four-cue Laplacian + decoder + high-encoder EGA comparison.
train_model \
    star-four-cue-laplacian-decoder-high-encoder-ega-e1-e2-channelwise-alpha \
    "star_four_cue_laplacian_decoder_high_encoder_ega_e1_e2_channelwise_alpha"
