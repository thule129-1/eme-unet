#!/usr/bin/env bash
# Train the five Star four-group EMA local-fusion ablations sequentially on
# ISIC 2018. Completed runs are skipped; interrupted runs resume from
# train.py's latest checkpoint.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_ega}"

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # Written after evaluation with the selected checkpoint.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    echo "Training $ablation -> $result_dir"
    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

# No-shuffle baseline: 4 x (PW -> GELU -> DW -> PW), then LN -> dense PW.
train_model star-four-ema-local-pw-gelu-dw-pw-dense-fusion \
    "star_four_ema_local_pw_gelu_dw_pw_dense_fusion"

# Clean dilation comparison to the preceding baseline: per-group DW rates 1/2/5/7.
train_model star-four-ema-local-pw-gelu-dilated-dw-1257-pw-dense-fusion \
    "star_four_ema_local_pw_gelu_dilated_dw_1257_pw_dense_fusion"

# Add GELU -> DWConv3x3 after the dense C_in -> C_out output projection.
train_model star-four-ema-local-pw-gelu-dw-pw-dense-gelu-dw-fusion \
    "star_four_ema_local_pw_gelu_dw_pw_dense_gelu_dw_fusion"

# ShuffleNet-style paths: channel shuffle followed by grouped pointwise fusion.
train_model star-four-ema-local-shuffle-gconv-dense-fusion \
    "star_four_ema_local_shuffle_gconv_dense_fusion"
train_model star-four-ema-local-shuffle-gconv-output-fusion \
    "star_four_ema_local_shuffle_gconv_output_fusion"
