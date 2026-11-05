#!/usr/bin/env bash
# Run five ISIC18 STAR rank-loss ablations sequentially.
# Start with: bash run_rank_loss_ablations.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python environment not found: $PYTHON_BIN" >&2
    echo "Create it first, or set PYTHON_BIN=/path/to/python." >&2
    exit 1
fi

COMMON_ARGS=(
    --dataset isic18
    --ghpa-ablation four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha
    --rank-loss
    --rank-loss-weight 0.05
)

run_experiment() {
    local experiment_name="$1"
    shift

    echo
    echo "============================================================"
    echo "Starting: ${experiment_name}"
    echo "============================================================"

    "$PYTHON_BIN" train.py "${COMMON_ARGS[@]}" "$@" \
        --work-dir "results_18_rank/${experiment_name}"
}

# 1. Threshold hinge: fg=0.05, bg=0.05, K=30, margin=0.3.
run_experiment "star_threshold_hinge_fg005_bg005_k30_margin03" \
    --rank-loss-k 30 \
    --rank-loss-margin 0.3 \
    --rank-foreground-threshold-weight 0.05 \
    --rank-background-threshold-weight 0.05

# 2. Threshold hinge: fg=0.05, bg=0.025, K=30, margin=0.3.
run_experiment "star_threshold_hinge_fg005_bg0025_k30_margin03" \
    --rank-loss-k 30 \
    --rank-loss-margin 0.3 \
    --rank-foreground-threshold-weight 0.05 \
    --rank-background-threshold-weight 0.025

# 3. Original pairwise Rank Loss: K=40, margin=0.1.
run_experiment "star_rank_original_k40_margin01" \
    --rank-loss-k 40 \
    --rank-loss-margin 0.1 \
    --rank-foreground-threshold-weight 0 \
    --rank-background-threshold-weight 0

# 4. Original pairwise Rank Loss: K=40, margin=0.3.
run_experiment "star_rank_original_k40_margin03" \
    --rank-loss-k 40 \
    --rank-loss-margin 0.3 \
    --rank-foreground-threshold-weight 0 \
    --rank-background-threshold-weight 0

# 5. Threshold hinge: fg=0.10, bg=0.025, K=30, margin=0.1.
run_experiment "star_threshold_hinge_fg01_bg0025_k30_margin01" \
    --rank-loss-k 30 \
    --rank-loss-margin 0.1 \
    --rank-foreground-threshold-weight 0.1 \
    --rank-background-threshold-weight 0.025
