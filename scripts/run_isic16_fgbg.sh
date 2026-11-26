#!/usr/bin/env bash
# fg/bg threshold-weight ablation of EME-UNet (STAR + TCR) on ISIC2016, seed 42.
# Same settings as the ISIC2018 model except the two threshold weights:
# lambda_TCR = 0.05, K = 30, margin = 0.3.
#
# The run fg = 0.025, bg = 0.025 is not here: it is results/eme_isic16.
#
#   fg     bg      purpose
#   0      0       rank loss only (no threshold terms)
#   0.025  0       foreground term only
#   0      0.025   background term only
#   0.1    0.025   more recall (same row as the ISIC2018 ablation)
#   0.025  0.05    stronger background term
#   0.025  0.01    weaker background term
#   0.01   0.025   same row as the ISIC2018 ablation
#   0.05   0.025   same row as the ISIC2018 ablation
#
#   bash scripts/run_isic16_fgbg.sh                       # all 8 runs, in order
#   nohup bash scripts/run_isic16_fgbg.sh > isic16_fgbg.out 2>&1 &   # overnight
#   bash scripts/run_isic16_fgbg.sh "0.05 0.01"           # only the named run(s), "fg bg"
#
# A finished run (test_per_image_metrics.csv exists) is skipped; an interrupted
# run resumes from its latest.pth because train.py resumes automatically.
# Pick the setting on the augmented validation set, never on the test set:
#   python evaluate_val_augmented.py --runs results/eme_isic16 results/eme_isic16_fg*_bg* \
#     --out-dir results_val_aug/isic16
set -u
cd "$(dirname "$0")/.."

# Only one copy of this script may run at a time: two copies share the same
# work dirs and corrupt each other's checkpoints (and train the same run twice).
LOCK="${TMPDIR:-/tmp}/run_isic16_fgbg.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "Another run_isic16_fgbg.sh is already running (lock: $LOCK). Exiting."; exit 1
fi

OUT=results
DEFAULT_RUNS=("0 0" "0.025 0" "0 0.025" "0.1 0.025" "0.025 0.05" "0.025 0.01" "0.01 0.025" "0.05 0.025")

if [ "$#" -gt 0 ]; then RUNS=("$@"); else RUNS=("${DEFAULT_RUNS[@]}"); fi

# Fail early, before an overnight job produces nothing.
for split in train val test; do
  for kind in images masks; do
    d="data/isic2016/$split/$kind"
    if [ ! -d "$d" ] || [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
      echo "Missing or empty: $d (copy data/isic2016 here first)"; exit 1
    fi
  done
done
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch does not see a CUDA GPU; train.py needs one."; exit 1
fi

failed=()
for cfg in "${RUNS[@]}"; do
  read -r fg bg <<< "$cfg"
  if [ -z "${fg:-}" ] || [ -z "${bg:-}" ]; then echo "Bad run '$cfg' (expected \"fg bg\")"; exit 1; fi
  name="eme_isic16_fg${fg//./}_bg${bg//./}"
  dir="$OUT/$name"
  if [ -f "$dir/test_per_image_metrics.csv" ]; then
    echo "[skip] $name (finished)"; continue
  fi
  echo "[run ] $name  fg=$fg bg=$bg  $(date '+%F %T')"
  python train.py --dataset isic16 --model star \
    --rank-loss --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3 \
    --rank-foreground-threshold-weight "$fg" --rank-background-threshold-weight "$bg" \
    --work-dir "$dir" || { echo "[FAIL] $name"; failed+=("$name"); }
done

echo "Done $(date '+%F %T')."
if [ "${#failed[@]}" -gt 0 ]; then echo "Failed runs: ${failed[*]}"; exit 1; fi
