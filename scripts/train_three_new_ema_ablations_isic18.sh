#!/usr/bin/env bash
# Train the three newest EMA ablations sequentially on ISIC 2018.
# The low-channel two-group variant runs first. Completed runs are skipped;
# an interrupted run resumes from its latest checkpoint through train.py.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_ega}"

train_model() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    # This file is written only after selected-checkpoint test evaluation.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

# Variant 3: C=24/C=32 use two EMA groups; C=48/C=64 retain four.
train_model ema-4-groups-2-groups-at-low-channel-stages \
    "ema_4_groups_2_groups_at_low_channel_stages"

# Variant 1: raw overlapping pairs, then independent 1x1 projections 2g -> g.
train_model ema-pairwise-groups-no-pair-ln-residual-ega-v4-channelwise-alpha \
    "ema_pairwise_groups_no_pair_ln_residual"

# Variant 2: raw overlapping pairs, keeping every pair at width 2g.
train_model ema-pairwise-groups-wide-no-pair-ln-residual-ega-v4-channelwise-alpha \
    "ema_pairwise_groups_wide_no_pair_ln_residual"
