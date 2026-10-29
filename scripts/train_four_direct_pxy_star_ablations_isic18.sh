#!/usr/bin/env bash
# Run the four Star direct-Pxy ratio ablations on ISIC 2018.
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
runs=(
    "star-three-ema-one-direct-pxy-last-group-ega-v4-channelwise-alpha:star_three_ema_one_direct_pxy_last_group"
    "star-two-ema-two-direct-shared-pxy-ega-v4-channelwise-alpha:star_two_ema_two_direct_shared_pxy"
    "star-one-ema-three-direct-shared-pxy-ega-v4-channelwise-alpha:star_one_ema_three_direct_shared_pxy"
    "star-two-ema-two-direct-shared-pxy-shared-projector-ega-v4-channelwise-alpha:star_two_ema_two_direct_shared_pxy_shared_projector"
)

for run in "${runs[@]}"; do
    ablation="${run%%:*}"
    result_dir="$results_root/${run#*:}"

    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        continue
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
done
