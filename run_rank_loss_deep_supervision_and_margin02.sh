#!/usr/bin/env bash
set -euo pipefail

# Run from any directory; output paths remain relative to the repository root.
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON="$ROOT_DIR/.venv/bin/python"
COMMON_ARGS=(
  --dataset isic18
  --ghpa-ablation four-group-ema-pw-gelu-dw-residual-ega-v4-channelwise-alpha
  --rank-loss
  --rank-loss-weight 0.05
  --rank-loss-k 30
  --rank-foreground-threshold-weight 0.025
  --rank-background-threshold-weight 0.025
)

# 1. Threshold-hinge Rank Loss at final output and gt_pre1.
#    K=30, margin=0.3, foreground/background threshold weights=0.025.
"$PYTHON" train.py "${COMMON_ARGS[@]}" \
  --rank-loss-pre-final \
  --rank-loss-margin 0.3 \
  --work-dir results_18_rank/star_threshold_hinge_fg0025_bg0025_k30_margin03_pre_final

# 2. Threshold-hinge Rank Loss at final output only.
#    K=30, margin=0.2, foreground/background threshold weights=0.025.
"$PYTHON" train.py "${COMMON_ARGS[@]}" \
  --rank-loss-margin 0.2 \
  --work-dir results_18_rank/star_threshold_hinge_fg0025_bg0025_k30_margin02
