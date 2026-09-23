#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
data_root="data/isic2017"
run_timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
run_root="${RUN_ROOT:-results/ega_stage_ablation_${run_timestamp}}"
stages=(e3 e4 d3)

on_error() {
    exit_code=$?
    echo "Stage ablation failed with exit code $exit_code." >&2
    echo "Inspect logs under: $run_root" >&2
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

if 'ega_stage' not in inspect.signature(EGEUNet).parameters:
    raise RuntimeError('EGEUNet does not provide stage-selectable EGA-Lite.')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable; refusing to start the GPU runs.')
print(f'GPU: {torch.cuda.get_device_name(0)}')
PY

mkdir -p "$run_root"
echo "Results root: $run_root"

for stage in "${stages[@]}"; do
    stage_dir="$run_root/$stage"
    echo "Starting EGA-Lite ${stage^^}-only training..."
    "$python_bin" -u train.py \
        --variant ega-lite \
        --ega-stage "$stage" \
        --eval-split val \
        --work-dir "$stage_dir" \
        2>&1 | tee "$run_root/$stage.console.log"

    metrics_csv="$stage_dir/val_per_image_metrics.csv"
    if [[ ! -s "$metrics_csv" ]]; then
        echo "Validation metrics CSV was not created: $metrics_csv" >&2
        exit 1
    fi
done

"$python_bin" - "$run_root" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
metrics = ('dice', 'iou', 'accuracy', 'sensitivity', 'specificity')
summary_rows = []
for stage in ('e3', 'e4', 'd3'):
    metrics_path = run_root / stage / 'val_per_image_metrics.csv'
    with metrics_path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    summary_rows.append({
        'stage': stage,
        'samples': len(rows),
        **{
            metric: statistics.fmean(float(row[metric]) for row in rows)
            for metric in metrics
        },
    })

summary_path = run_root / 'validation_summary.csv'
with summary_path.open('w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=('stage', 'samples', *metrics))
    writer.writeheader()
    writer.writerows(summary_rows)

print('Validation summary (mean per image):')
for row in sorted(summary_rows, key=lambda item: item['dice'], reverse=True):
    print(
        f"  {row['stage'].upper()}: dice={row['dice']:.6f}, "
        f"iou={row['iou']:.6f}, sensitivity={row['sensitivity']:.6f}, "
        f"specificity={row['specificity']:.6f}"
    )
print(f'Summary CSV: {summary_path}')
PY

echo "All E3/E4/D3 stage-ablation runs completed successfully."
echo "Compare validation results under: $run_root"
echo "The test split was not used by this screening script."
