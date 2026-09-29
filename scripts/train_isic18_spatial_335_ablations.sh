#!/usr/bin/env bash
# Train the three spatial-prior GHPA ablations sequentially on ISIC 2018.
# Each run gets the same seed and construction-time rotation angle.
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
result_root="results/isic18_spatial_335_ablations_${run_id}"

train_variant() {
    local variant="$1"
    local label="$2"

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$variant" \
        --work-dir "${result_root}/${label}"
}

# 1. 3/3/5 only in encoder4; all feature/prior directional convolutions are DW.
train_variant "spatial-335-prior-dw" "01_prior_dw"

# 2. Add DW -> GELU -> 1x1 only to feature directional branches.
train_variant "spatial-335-feature-mix" "02_feature_mix"

# 3. Add DW -> GELU -> 1x1 to both feature and prior directional branches.
train_variant "spatial-335-feature-prior-mix" "03_feature_prior_mix"
