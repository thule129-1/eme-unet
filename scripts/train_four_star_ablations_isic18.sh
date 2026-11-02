#!/usr/bin/env bash
# Train the four controlled ISIC18 ablations from the same residual EMA/EGA
# base, one after another. Completed runs are skipped by their metrics file.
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
base_ablation="four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha"
base_prefix="four_group_ema_pw_gelu_dw_residual_ega_v4_channelwise_alpha"

run_ablation() {
    local label="$1"
    local result_dir="$2"
    shift 2

    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed [$label]: $result_dir"
        return
    fi

    echo "Starting [$label]: $result_dir"
    "$python_bin" train.py \
        --dataset isic18 \
        "$@" \
        --work-dir "$result_dir"
}

run_ablation \
    "1/4 BCE + Tversky (alpha=0.55, beta=0.50)" \
    "$results_root/${base_prefix}_bce_tversky_alpha_055_beta_050" \
    --ghpa-ablation "$base_ablation" \
    --bce-tversky-loss \
    --bce-tversky-alpha 0.55 \
    --bce-tversky-beta 0.50

run_ablation \
    "2/4 Bottleneck channel attention" \
    "$results_root/star_bottleneck_channel_attn" \
    --ghpa-ablation star-bottleneck-channel-attn

run_ablation \
    "3/4 Bottleneck residual CBAM-3x3" \
    "$results_root/star_bottleneck_cbam3_attn" \
    --ghpa-ablation star-bottleneck-cbam3-attn

run_ablation \
    "4/4 Bottleneck RGF" \
    "$results_root/star_bottleneck_rgf" \
    --ghpa-ablation star-bottleneck-rgf
