#!/usr/bin/env bash
# Phase 2: run experiments 3 and 4 only after reviewing phase-1 results.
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
result_root="results/isic18_spatial_phase2_${run_id}"

train_variant() {
    local variant="$1"
    local label="$2"

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$variant" \
        --work-dir "${result_root}/${label}"
}

# 3. 3/3/5 only in encoder4; channel mixing is applied to feature branches only.
train_variant "spatial-335-feature-mix" "03_335_feature_mix"

# 4. 3/3/5 only in encoder4; channel mixing is applied to feature and prior branches.
train_variant "spatial-335-feature-prior-mix" "04_335_feature_prior_mix"
