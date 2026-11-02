#!/usr/bin/env bash
# Train one global BCE + Tversky (.55 FP / .50 FN) run. Unlike the size-aware
# variants, every image and every deep-supervision head uses these same terms.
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
ablation="${GHPA_ABLATION:-four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha}"
run_prefix="${RUN_PREFIX:-four_group_ema_pw_gelu_dw_residual_ega_v4_channelwise_alpha}"

result_dir="$results_root/${run_prefix}_bce_tversky_alpha_055_beta_050"
if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
    echo "Skipping completed run: $result_dir"
    exit 0
fi

"$python_bin" train.py \
    --dataset isic18 \
    --ghpa-ablation "$ablation" \
    --bce-tversky-loss \
    --bce-tversky-alpha 0.55 \
    --bce-tversky-beta 0.50 \
    --work-dir "$result_dir"
