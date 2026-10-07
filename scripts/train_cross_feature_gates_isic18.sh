#!/usr/bin/env bash
# Train the two shared-projector cross-feature gate post-fusion ablations on
# ISIC 2018. Each run uses a stable, ablation-specific directory in results/.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-cross-share-local-postmix \
    --work-dir "results/gsab-cross-share-local-postmix"

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation gsab-cross-share-postmix \
    --work-dir "results/gsab-cross-share-postmix"
