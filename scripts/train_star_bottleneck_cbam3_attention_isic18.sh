#!/usr/bin/env bash
# Full residual CBAM at t6 (H/32), using a 3x3 spatial gate instead of the
# original CBAM 7x7 kernel. The residual four-group EMA + EGA-v4 base is kept.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="${RESULTS_DIR:-results_18_ega/star_bottleneck_cbam3_attn}"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation star-bottleneck-cbam3-attn \
    --work-dir "$result_dir"
