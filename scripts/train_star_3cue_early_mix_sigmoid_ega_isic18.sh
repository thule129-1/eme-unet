#!/usr/bin/env bash
# STAR 3-cue early-mix sigmoid EGA at E1/E2.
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
result_dir="$results_root/star_3cue_early_mix_sigmoid_ega_e1e2_cwa"

if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-3cue-early-mix-sigmoid-ega-e1e2-cwa \
    --work-dir "$result_dir"
