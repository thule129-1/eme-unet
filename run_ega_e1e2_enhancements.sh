#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
data_root="${DATA_ROOT:-data/isic2017}"
run_timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
run_root="${RUN_ROOT:-results/ega_e1e2_enhancements_${run_timestamp}}"
baseline_metrics="${BASELINE_METRICS:-results/ega_stage_ablation_20260923_035822/baseline/val_per_image_metrics.csv}"
modes=(artifact region combined)

on_error() {
    exit_code=$?
    echo "E1+E2 enhancement experiments failed with exit code $exit_code." >&2
    echo "Inspect logs under: $run_root" >&2
    echo "Resume with: RUN_ROOT='$run_root' bash '$0'" >&2
    exit "$exit_code"
}
trap on_error ERR

if [[ ! -x "$python_bin" ]]; then
    echo "Python environment not found or not executable: $python_bin" >&2
    exit 1
fi

for split in train val; do
    if [[ ! -d "$data_root/$split/images" || ! -d "$data_root/$split/masks" ]]; then
        echo "Dataset split is missing under: $data_root/$split" >&2
        exit 1
    fi
done

"$python_bin" - <<'PY'
import inspect
import torch
from models.egeunet import EGEUNet

parameters = inspect.signature(EGEUNet).parameters
if 'ega_enhancement' not in parameters:
    raise RuntimeError('EGEUNet does not provide ega_enhancement.')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable; refusing to start overnight runs.')

print(f'PyTorch: {torch.__version__}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'CUDA capability: {torch.cuda.get_device_capability(0)}')
PY

mkdir -p "$run_root"
echo "Results root: $run_root"
echo "Seed: 42 (from configs/config_setting.py)"
echo "Evaluation split: val"

for mode in "${modes[@]}"; do
    mode_dir="$run_root/$mode"
    metrics_csv="$mode_dir/val_per_image_metrics.csv"
    console_log="$run_root/$mode.console.log"

    if [[ -s "$metrics_csv" ]]; then
        echo "Skipping completed mode '$mode': $metrics_csv"
        continue
    fi

    echo "Starting EGA E1+E2 enhancement: $mode"
    echo "Output directory: $mode_dir"
    PYTHONUNBUFFERED=1 "$python_bin" -u train.py \
        --variant ega-lite \
        --ega-enhancement "$mode" \
        --eval-split val \
        --work-dir "$mode_dir" \
        2>&1 | tee -a "$console_log"

    if [[ ! -s "$metrics_csv" ]]; then
        echo "Validation metrics CSV was not created: $metrics_csv" >&2
        exit 1
    fi
    echo "Completed mode '$mode'."
done

"$python_bin" - "$run_root" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
metrics = ('dice', 'iou', 'accuracy', 'sensitivity', 'specificity')
summary_rows = []
for mode in ('artifact', 'region', 'combined'):
    metrics_path = run_root / mode / 'val_per_image_metrics.csv'
    with metrics_path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    summary_rows.append({
        'mode': mode,
        'samples': len(rows),
        **{
            metric: statistics.fmean(float(row[metric]) for row in rows)
            for metric in metrics
        },
    })

summary_path = run_root / 'validation_summary.csv'
with summary_path.open('w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=('mode', 'samples', *metrics))
    writer.writeheader()
    writer.writerows(summary_rows)

print('Validation summary (mean per image):')
for row in sorted(summary_rows, key=lambda item: item['dice'], reverse=True):
    print(
        f"  {row['mode']}: dice={row['dice']:.6f}, "
        f"iou={row['iou']:.6f}, sensitivity={row['sensitivity']:.6f}, "
        f"specificity={row['specificity']:.6f}"
    )
print(f'Summary CSV: {summary_path}')
PY

if [[ -s "$baseline_metrics" ]]; then
    echo "Running paired significance tests against: $baseline_metrics"
    for mode in "${modes[@]}"; do
        candidate_metrics="$run_root/$mode/val_per_image_metrics.csv"
        for metric in dice iou; do
            significance_log="$run_root/$mode.${metric}.significance.txt"
            {
                echo "Mode: $mode"
                echo "Metric: $metric"
                "$python_bin" significance_test.py \
                    --baseline "$baseline_metrics" \
                    --candidate "$candidate_metrics" \
                    --metric "$metric" \
                    --test ttest \
                    --alternative two-sided
            } 2>&1 | tee "$significance_log"
        done
    done
else
    echo "Baseline metrics not found; skipping significance tests: $baseline_metrics" >&2
    echo "Set BASELINE_METRICS=/path/to/baseline.csv when resuming to enable them." >&2
fi

echo "All E1+E2 enhancement experiments completed successfully."
echo "Results: $run_root"
