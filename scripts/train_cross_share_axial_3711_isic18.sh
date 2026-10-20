#!/usr/bin/env bash
# Train cross-share with axial feature kernels 3/7/11 for x1/x2/x3.
# GHPA changes only; GAB/decoder retain the paper baseline configuration.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="results_18_off/gsab_cross_share_axial_3711"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-cross-share-axial-3711 \
    --work-dir "$result_dir"
