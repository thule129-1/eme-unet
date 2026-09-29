#!/usr/bin/env bash
# Four symmetric shared-P directional GHPA groups on ISIC 2018.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    exit 1
fi

run_id="$(date +%Y%m%d_%H%M%S)"
"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation spatial-333-four-group-shared-p-mix \
    --work-dir "results/isic18_spatial_four_group_shared_p_${run_id}/01_333_four_group_shared_p_mix"
