#!/usr/bin/env bash
# STAR with EGA's PWConv1x1 -> GELU -> DWConv3x3 scalar-mask head at E1/E2.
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
result_dir="$results_root/star_ega_pw_gelu_dw_mask_e1_e2_channelwise_alpha"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-ega-pw-gelu-dw-mask-e1-e2-channelwise-alpha \
    --work-dir "$result_dir"
