#!/usr/bin/env bash
# Train residual four-group EMA with PW -> GELU -> DW -> GELU -> PW fusion.
# A completed run is skipped; train.py resumes an interrupted run from latest.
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
result_dir="$results_root/four_group_ema_pw_gelu_dw_gelu_pw_fusion_ega_v4_channelwise_alpha"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation four-group-ema-pw-gelu-dw-residual-pw-gelu-dw-gelu-pw-fusion-ega-v4-channelwise-alpha \
    --work-dir "$result_dir"
