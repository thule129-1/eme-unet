#!/usr/bin/env bash
# Train the two new GHPA-only ablations and a separate paper-GHPA + EGA v2
# run on ISIC 2018. EGA v2 is intentionally not combined with either GHPA
# ablation: those runs preserve the paper baseline outside GHPA.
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
    local result_dir="$1"
    shift

    # A per-image test CSV is written only after checkpoint selection and the
    # final test evaluation, so it identifies a completed run safely.
    if [[ -e "$result_dir/test_per_image_metrics.csv" ]]; then
        echo "Skipping completed run: $result_dir"
        return 0
    fi

    "$python_bin" train.py \
        --dataset isic18 \
        --work-dir "$result_dir" \
        "$@"
}

# GHPA-only: cross-share over X1--X4 plus resolution-aware local dilation.
train_model \
    "results_train_test_18/gsab_cross_share_all_groups_dilated_local_7521" \
    --ghpa-ablation gsab-cross-share-all-groups-dilated-local-7521

# GHPA-only: the same model plus X4 fixed AvgPool2d 3/2/1 residual context.
train_model \
    "results_train_test_18/gsab_cross_share_all_groups_dilated_local_7521_x4_avgpool2d_321" \
    --ghpa-ablation gsab-cross-share-all-groups-dilated-local-7521-x4-avgpool2d-321

# EGA v2 is evaluated independently on the paper GHPA; GAB remains intact.
train_model \
    "results_train_test_18/original_ghpa_ega_v2" \
    --ghpa-ablation original-ghpa \
    --ega-v2
