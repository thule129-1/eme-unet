#!/usr/bin/env bash
# Train the three self-prior ablations not covered by an existing
# gsab-self-prior-only run, sequentially on ISIC 2017.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

train_model() {
    local ablation="$1"
    local result_dir="$2"

    # train.py resumes when latest.pth exists.  Stop rather than mixing a
    # previous experiment with a new run.
    if [[ -e "$result_dir/checkpoints/latest.pth" ]]; then
        echo "Refusing to resume an existing run: $result_dir" >&2
        echo "Choose a new result directory or move the old run first." >&2
        exit 1
    fi

    "$python_bin" train.py \
        --dataset isic17 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

train_model gsab-self-prior-plus-feature \
    "results/gsab-self-prior-plus-feature"
train_model gsab-self-prior-plus-feature-plus-cross-share \
    "results/gsab-self-prior-plus-feature-plus-cross-share"
train_model gsab-self-prior-plus-feature-plus-sigmoid-cross-share \
    "results/gsab-self-prior-plus-feature-plus-sigmoid-cross-share"
