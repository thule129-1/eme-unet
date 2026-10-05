#!/usr/bin/env bash
# Train GSAB-gated on ISIC 2018.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

run_id="$(date +%Y%m%d_%H%M%S)"
"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-gated \
    --work-dir "results/isic18_gsab_gated_${run_id}"
