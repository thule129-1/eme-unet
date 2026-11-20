#!/usr/bin/env bash
# Ablation tables A (plain U-Net ladder) and D (remove one detail from STAR).
# ISIC2018, seed 42, current augmentation (per-image random rotation).
#
#   Table A (no TCR)                       --model
#     plain            plain U-Net         plain
#     plain_gma        + GMA               plain_gma
#     plain_gab_egab   + EGAB (GAB + edge guide)   plain_gab_egab
#   Table D (STAR + TCR, one detail removed)
#     no_gate          GMA without residual gate           star_no_gate
#     direct_value     EGAB residual value = skip          star_direct_value
#     no_decoder_ctx   EGAB mask without decoder feature   star_no_decoder_context
#
# Reused, not rerun: A row "+GMA +EGAB" (results_macro/gma_egab), the full
# model (results_18_star/6-11/star_threshold_hinge_fg0025_bg0025_k30_margin03_*)
# and "EGAB without edge guide" (results_macro/gma_tcr).
#
#   bash scripts/run_ablation_tables.sh                  # all 6 runs, in order
#   bash scripts/run_ablation_tables.sh plain no_gate    # only the named runs
#
# A finished run (test_per_image_metrics.csv exists) is skipped; an interrupted
# run resumes from its latest.pth because train.py resumes automatically.
set -u
cd "$(dirname "$0")/.."

OUT=results_ablation
# TCR = threshold-calibrated rank loss, the selected hyper-parameters.
TCR=(--rank-loss
     --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3
     --rank-foreground-threshold-weight 0.025
     --rank-background-threshold-weight 0.025)

# name : model preset : loss flags
declare -A MODEL=(
  [plain]=plain [plain_gma]=plain_gma [plain_gab_egab]=plain_gab_egab
  [no_gate]=star_no_gate [direct_value]=star_direct_value
  [no_decoder_ctx]=star_no_decoder_context
)
declare -A USE_TCR=(
  [plain]=0 [plain_gma]=0 [plain_gab_egab]=0
  [no_gate]=1 [direct_value]=1 [no_decoder_ctx]=1
)
ORDER=(plain plain_gma plain_gab_egab no_gate direct_value no_decoder_ctx)

FAILED=0
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=("${ORDER[@]}")

for name in "${RUNS[@]}"; do
  if [ -z "${MODEL[$name]+x}" ]; then
    echo "unknown run: $name (choose from: ${ORDER[*]})" >&2
    continue
  fi
  dir="$OUT/$name"
  if [ -f "$dir/test_per_image_metrics.csv" ]; then
    echo "[skip] $name (already finished)"
    continue
  fi
  extra=()
  [ "${USE_TCR[$name]}" = 1 ] && extra=("${TCR[@]}")
  echo "[run ] $name  model=${MODEL[$name]}  tcr=${USE_TCR[$name]}"
  python train.py --dataset isic18 --model "${MODEL[$name]}" \
    ${extra[@]+"${extra[@]}"} --work-dir "$dir" \
    || { echo "[FAIL] $name" >&2; FAILED=1; }
done
exit "$FAILED"
