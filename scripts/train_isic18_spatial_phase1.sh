#!/usr/bin/env bash
# Phase 1: run experiments 1 and 2 on ISIC 2018.
# Both runs use the same seed and construction-time rotation angle.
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
result_root="results/isic18_spatial_phase1_${run_id}"

train_variant() {
    local variant="$1"
    local label="$2"

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$variant" \
        --work-dir "${result_root}/${label}"
}

# 1. 3/3/3 everywhere; feature and prior both use DW -> GELU -> 1x1.
train_variant "spatial-333-feature-prior-mix" "01_333_feature_prior_mix"

# 2. 3/3/5 only in encoder4; feature and prior use depth-wise convolution only.
train_variant "spatial-335-prior-dw" "02_335_prior_dw"
