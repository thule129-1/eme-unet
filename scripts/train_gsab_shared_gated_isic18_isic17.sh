#!/usr/bin/env bash
# Run the shared-projector gated GSAB experiment on ISIC 2018 and ISIC 2017,
# then rerun GSAB-gated on ISIC 2017.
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
    --ghpa-ablation gsab-shared-projection-gated \
    --work-dir "results/isic18_gsab_shared_projection_gated_${run_id}"

"$python_bin" train.py \
    --dataset isic17 \
    --ghpa-ablation gsab-shared-projection-gated \
    --work-dir "results_17/isic17_gsab_shared_projection_gated_${run_id}"

"$python_bin" train.py \
    --dataset isic17 \
    --ghpa-ablation gsab-gated \
    --work-dir "results_17/isic17_gsab_gated_${run_id}"
