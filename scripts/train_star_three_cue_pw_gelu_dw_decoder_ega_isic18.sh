#!/usr/bin/env bash
# STAR with three-cue EGA whose decoder cue is PWConv -> GELU -> DWConv.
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
result_dir="$results_root/star_three_cue_pw_gelu_dw_decoder_ega_e1_e2_channelwise_alpha"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-three-cue-pw-gelu-dw-decoder-ega-e1-e2-channelwise-alpha \
    --work-dir "$result_dir"
