#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
eval_split="${EVAL_SPLIT:-test}"
run_timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
run_root="${RUN_ROOT:-results/ega_v4_e1_isic18_${run_timestamp}}"
data_root="./data/isic2018"

# output-directory name : --ega-enhancement value
experiments=(
    "ega_v4_e1:ega_v4_e1"
    "ega_v4_e1_e2:ega_v4"
)

on_error() {
    exit_code=$?
    echo "EGA v4 E1/E1+E2 ISIC18 ablation failed with exit code $exit_code." >&2
    echo "Inspect logs under: $run_root" >&2
    echo "Resume with: RUN_ROOT='$run_root' bash '$0'" >&2
    exit "$exit_code"
}
trap on_error ERR

if [[ ! -x "$python_bin" ]]; then
    echo "Python environment not found or not executable: $python_bin" >&2
    exit 1
fi

if [[ "$eval_split" != "val" && "$eval_split" != "test" ]]; then
    echo "EVAL_SPLIT must be 'val' or 'test', got: $eval_split" >&2
    exit 1
fi

required_splits=(train val)
if [[ "$eval_split" == "test" ]]; then
    required_splits+=(test)
fi
for split in "${required_splits[@]}"; do
    if [[ ! -d "$data_root/$split/images" || ! -d "$data_root/$split/masks" ]]; then
        echo "Dataset split is missing: $data_root/$split/{images,masks}" >&2
        exit 1
    fi
done

mkdir -p "$run_root"
echo "Results root: $run_root"
echo "Dataset: isic18 ($data_root)"
echo "Evaluation split: $eval_split"
echo "Variants: EGA v4 E1, EGA v4 E1+E2"

for experiment in "${experiments[@]}"; do
    IFS=: read -r run_name enhancement <<< "$experiment"
    run_dir="$run_root/$run_name"
    metrics_csv="$run_dir/${eval_split}_per_image_metrics.csv"
    console_log="$run_dir/console.log"

    if [[ -s "$metrics_csv" ]]; then
        echo "Skipping completed '$run_name': $metrics_csv"
        continue
    fi

    mkdir -p "$run_dir"
    echo "Starting '$run_name' ($enhancement)..."
    PYTHONUNBUFFERED=1 "$python_bin" -u train.py \
        --dataset isic18 \
        --variant ega-lite \
        --ega-enhancement "$enhancement" \
        --eval-split "$eval_split" \
        --work-dir "$run_dir" \
        2>&1 | tee -a "$console_log"
    echo "Completed '$run_name'."
done

echo "All ISIC18 EGA v4 E1/E1+E2 ablations completed successfully."
echo "Results: $run_root"
