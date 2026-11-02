#!/usr/bin/env bash
# Train the STAR three-cue sigmoid-EGA late-mix and early-mix variants on ISIC18.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to the Python interpreter for this project." >&2
    exit 1
fi

results_root="${RESULTS_ROOT:-results_18_star}"

run_variant() {
    local ablation="$1"
    local run_name="$2"
    local result_dir="$results_root/$run_name"

    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --ghpa-ablation "$ablation" \
        --work-dir "$result_dir"
}

# DWConv works on the separate 3C cue groups before the final PWConv mix.
run_variant \
    star-3cue-late-mix-sigmoid-ega-e1e2-cwa \
    star_3cue_late_mix_sigmoid_ega_e1e2_cwa

# PWConv combines/reduces cues to C before local DWConv refinement.
run_variant \
    star-3cue-early-mix-sigmoid-ega-e1e2-cwa \
    star_3cue_early_mix_sigmoid_ega_e1e2_cwa
