#!/usr/bin/env bash
# Macro ablation on ISIC2018, seed 42, current augmentation (per-image random
# rotation).  Runs the 7 missing rows; the full model (GMA + EGAB + TCR) is
# reused from results_18_star/6-11/star_threshold_hinge_fg0025_bg0025_k30_margin03_*.
#
#   bash scripts/run_macro_ablation.sh            # all 7 runs, in order
#   bash scripts/run_macro_ablation.sh gma tcr    # only the named runs
#
# A finished run (test_per_image_metrics.csv exists) is skipped; an interrupted
# run resumes from its latest.pth because train.py resumes automatically.
set -u
cd "$(dirname "$0")/.."

OUT=results_macro
# TCR = threshold-calibrated rank loss, the selected hyper-parameters.
TCR=(--rank-loss
     --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3
     --rank-foreground-threshold-weight 0.025
     --rank-background-threshold-weight 0.025)

# name : model preset : loss flags
declare -A MODEL=(
  [baseline]=baseline [gma]=gma [egab]=egab [tcr]=baseline
  [gma_egab]=star [egab_tcr]=egab [gma_tcr]=gma
)
declare -A USE_TCR=(
  [baseline]=0 [gma]=0 [egab]=0 [tcr]=1
  [gma_egab]=0 [egab_tcr]=1 [gma_tcr]=1
)
ORDER=(baseline gma egab gma_egab tcr egab_tcr gma_tcr)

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
    "${extra[@]}" --work-dir "$dir" || echo "[FAIL] $name" >&2
done
