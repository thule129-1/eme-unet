#!/usr/bin/env bash
# Train full HWD and channel-split HWD sequentially with isolated outputs.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    echo "Set PYTHON_BIN to a valid Python executable, or create .venv first." >&2
    exit 1
fi

run_stamp="$(date +%Y%m%d_%H%M%S)"
results_root="results/hwd"
for variant in full split; do
    run_dir="${results_root}/${variant}_${run_stamp}/"
    echo "=== Training HWD variant: ${variant} ==="
    "$python_bin" train.py --hwd-variant "$variant" --work-dir "$run_dir"
done
