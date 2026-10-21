#!/usr/bin/env bash
# Train the controlled GSAB cross-share-only + EGA-v4 channelwise-alpha run
# on ISIC 2018.  This keeps the cross-share GHPA path; it does not switch to
# use_original_ghpa.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

result_dir="results_18_off/gsab_cross_share_only_ega_v4_channelwise_alpha"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-cross-share-only-ega-v4-channelwise-alpha \
    --work-dir "$result_dir"
