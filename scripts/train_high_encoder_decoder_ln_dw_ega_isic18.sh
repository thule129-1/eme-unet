#!/usr/bin/env bash
# Train the LN -> DWConv -> GELU -> PWConv joint high-encoder/decoder EGA
# context ablation on ISIC 2018. Extra train.py options are forwarded intact.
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
run_name="four_group_ema_ega_v4_channelwise_alpha_high_encoder_decoder_ln_dw_full_width_mask"
result_dir="$results_root/$run_name"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha-high-encoder-decoder-ln-dw-full-width-mask \
    --work-dir "$result_dir" \
    "$@"
