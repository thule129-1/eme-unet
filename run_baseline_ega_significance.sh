#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
data_root="${DATA_ROOT:-data/isic2017}"
run_timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
run_root="${RUN_ROOT:-results/baseline_vs_ega_${run_timestamp}}"
baseline_dir="$run_root/baseline"
ega_dir="$run_root/ega_lite"

on_error() {
    exit_code=$?
    echo "Experiment failed with exit code $exit_code." >&2
    echo "Inspect logs under: $run_root" >&2
    exit "$exit_code"
}
trap on_error ERR

if [[ ! -x "$python_bin" ]]; then
    echo "Python environment not found or not executable: $python_bin" >&2
    exit 1
fi

if [[ ! -d "$data_root/val/images" || ! -d "$data_root/val/masks" ]]; then
    echo "Validation split is missing under: $data_root/val" >&2
    exit 1
fi

count_files() {
    local directory="$1"
    if [[ ! -d "$directory" ]]; then
        echo 0
        return
    fi
    find "$directory" -maxdepth 1 -type f -print | wc -l
}

val_images="$(count_files "$data_root/val/images")"
val_masks="$(count_files "$data_root/val/masks")"
test_images="$(count_files "$data_root/test/images")"
test_masks="$(count_files "$data_root/test/masks")"

if [[ "$val_images" == "325" && "$val_masks" == "325" \
      && "$test_images" == "325" && "$test_masks" == "325" ]]; then
    echo "Existing 325/325 validation/test split found; keeping it unchanged."
else
    echo "Unexpected validation/test split:" >&2
    echo "  val images/masks: $val_images/$val_masks" >&2
    echo "  test images/masks: $test_images/$test_masks" >&2
    echo "Run split_val_test.py separately before starting this script." >&2
    echo "Expected 325 validation pairs and 325 test pairs." >&2
    exit 1
fi

"$python_bin" - <<'PY'
import inspect
import torch
from models.egeunet import EGEUNet

if 'use_ega_lite' not in inspect.signature(EGEUNet).parameters:
    raise RuntimeError('This branch does not provide EGEUNet(use_ega_lite=...).')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable; refusing to start an overnight GPU run.')
print(f'GPU: {torch.cuda.get_device_name(0)}')
PY

mkdir -p "$run_root"

echo "Results root: $run_root"
echo "Starting baseline training..."
"$python_bin" -u train.py \
    --variant baseline \
    --work-dir "$baseline_dir" \
    2>&1 | tee "$run_root/baseline.console.log"

baseline_csv="$baseline_dir/test_per_image_metrics.csv"
if [[ ! -s "$baseline_csv" ]]; then
    echo "Baseline metrics CSV was not created: $baseline_csv" >&2
    exit 1
fi

echo "Starting EGA-Lite training..."
"$python_bin" -u train.py \
    --variant ega-lite \
    --work-dir "$ega_dir" \
    2>&1 | tee "$run_root/ega_lite.console.log"

ega_csv="$ega_dir/test_per_image_metrics.csv"
if [[ ! -s "$ega_csv" ]]; then
    echo "EGA-Lite metrics CSV was not created: $ega_csv" >&2
    exit 1
fi

echo "Running paired significance test..."
"$python_bin" significance_test.py \
    --baseline "$baseline_csv" \
    --candidate "$ega_csv" \
    --metric dice \
    --test ttest \
    --alternative two-sided \
    2>&1 | tee "$run_root/significance.txt"

echo "All steps completed successfully."
echo "Baseline results: $baseline_dir"
echo "EGA-Lite results: $ega_dir"
echo "Significance report: $run_root/significance.txt"
