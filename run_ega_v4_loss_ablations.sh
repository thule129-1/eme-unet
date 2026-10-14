#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
eval_split="${EVAL_SPLIT:-test}"
run_timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
run_root="${RUN_ROOT:-results/ega_v4_loss_ablations_${run_timestamp}}"

# name : loss alpha beta gamma (gamma is ignored for BCE + Tversky)
experiments=(
    "tversky_a055_b045 bce-tversky 0.55 0.45"
    "tversky_a060_b040 bce-tversky 0.60 0.40"
    "tversky_a065_b035 bce-tversky 0.65 0.35"
    "focal_tversky_a060_b040_g133 bce-focal-tversky 0.60 0.40 1.33"
)

on_error() {
    exit_code=$?
    echo "EGA v4 loss ablation failed with exit code $exit_code." >&2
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

data_root="$("$python_bin" -c 'from configs.config_setting import setting_config; print(setting_config.data_path)')"
required_splits=(train val)
if [[ "$eval_split" == "test" ]]; then
    required_splits+=(test)
fi
for split in "${required_splits[@]}"; do
    if [[ ! -d "$data_root/$split/images" || ! -d "$data_root/$split/masks" ]]; then
        echo "Dataset split is missing under configured data_path: $data_root/$split" >&2
        exit 1
    fi
done

mkdir -p "$run_root"
echo "Results root: $run_root"
echo "Configured dataset path: $data_root"
echo "Evaluation split: $eval_split"

for experiment in "${experiments[@]}"; do
    read -r name loss alpha beta gamma <<< "$experiment"
    run_dir="$run_root/$name"
    metrics_csv="$run_dir/${eval_split}_per_image_metrics.csv"
    console_log="$run_dir/console.log"

    if [[ -s "$metrics_csv" ]]; then
        echo "Skipping completed '$name': $metrics_csv"
        continue
    fi

    command=(
        "$python_bin" -u train.py
        --variant ega-lite
        --ega-enhancement ega_v4
        --loss "$loss"
        --tversky-alpha "$alpha"
        --tversky-beta "$beta"
        --eval-split "$eval_split"
        --work-dir "$run_dir"
    )
    if [[ -n "${gamma:-}" ]]; then
        command+=(--focal-tversky-gamma "$gamma")
    fi

    mkdir -p "$run_dir"
    echo "Starting '$name'..."
    PYTHONUNBUFFERED=1 "${command[@]}" 2>&1 | tee -a "$console_log"
    echo "Completed '$name'."
done

echo "All EGA v4 loss ablations completed successfully."
echo "Results: $run_root"
