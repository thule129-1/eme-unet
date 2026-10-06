#!/usr/bin/env bash
# Train the shared- and separate-projector cross-feature gate ablations on
# ISIC 2018. Both results use the same timestamp and are stored under results/.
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
    --ghpa-ablation gsab-cross-feature-gate-shared-projection \
    --work-dir "results/isic18_gsab_cross_feature_gate_shared_${run_id}"

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-cross-feature-gate-separate-projection \
    --work-dir "results/isic18_gsab_cross_feature_gate_separate_${run_id}"
