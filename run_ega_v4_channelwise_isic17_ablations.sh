#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
eval_split="${EVAL_SPLIT:-test}"
run_root="${RUN_ROOT:-results}"
variants=(ega_v4_channelwise ega_v4_channelwise_region ega_v4_context_gn)

on_error() {
    exit_code=$?
    echo "EGA v4 channel-wise ISIC2017 ablation failed with exit code $exit_code." >&2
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

# train.py obtains its dataset from configs/config_setting.py. Refuse to run if
# the configuration still points at ISIC2018: this script must be compared only
# with the ISIC2017 baseline and EGA v4 runs.
mapfile -t config_values < <(
    "$python_bin" -c \
        'from configs.config_setting import setting_config; print(setting_config.datasets); print(setting_config.data_path)'
)
configured_dataset="${config_values[0]:-}"
data_root="${config_values[1]:-}"
if [[ "$configured_dataset" != "isic17" ]]; then
    echo "Configured dataset is '$configured_dataset', expected 'isic17'." >&2
    echo "Set setting_config.datasets = 'isic17' before running this script." >&2
    exit 1
fi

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
echo "Configured dataset: $configured_dataset ($data_root)"
echo "Evaluation split: $eval_split"
echo "Variants: ${variants[*]}"

for variant in "${variants[@]}"; do
    run_dir="$run_root/$variant"
    metrics_csv="$run_dir/${eval_split}_per_image_metrics.csv"
    console_log="$run_dir/console.log"

    if [[ -s "$metrics_csv" ]]; then
        echo "Skipping completed '$variant': $metrics_csv"
        continue
    fi

    mkdir -p "$run_dir"
    echo "Starting '$variant'..."
    PYTHONUNBUFFERED=1 "$python_bin" -u train.py \
        --variant ega-lite \
        --ega-enhancement "$variant" \
        --eval-split "$eval_split" \
        --work-dir "$run_dir" \
        2>&1 | tee -a "$console_log"
    echo "Completed '$variant'."
done

echo "All EGA v4 channel-wise ISIC2017 ablations completed successfully."
echo "Results: $run_root"
