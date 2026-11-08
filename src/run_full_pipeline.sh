#!/usr/bin/env bash
# Resume the final project pipeline. Training and validation finish before the
# held-out test split is evaluated.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
DATA="$ROOT/data/splits/plantvillage_all_modalities_audited"
OUTPUT="$ROOT/results/plantvillage_full"
export TORCH_HOME="$ROOT/models/torch_cache"
export MPLCONFIGDIR="/tmp/plantvillage_mpl_cache"

run_training() {
  local modality="$1"
  "$PYTHON" -u "$ROOT/src/train_models.py" \
    --data "$DATA" --modality "$modality" --output "$OUTPUT" \
    --epochs 10 --patience 2 --batch-size 128 --image-size 64 \
    --train-fraction 1.0 --resume --defer-test
}

# Independent modalities may train concurrently. Each uses its own checkpoints
# and result directory. wait ensures testing cannot begin until all are done.
run_training color & color_pid=$!
run_training grayscale & grayscale_pid=$!
run_training segmented & segmented_pid=$!
wait "$color_pid"
wait "$grayscale_pid"
wait "$segmented_pid"

for modality in color grayscale segmented; do
  "$PYTHON" -u "$ROOT/src/validate_models.py" \
    --data "$DATA" --modality "$modality" --output "$OUTPUT" \
    --image-size 64 --batch-size 128
done

# Final test evaluation begins only after every model has completed training
# and independent validation.
for modality in color grayscale segmented; do
  "$PYTHON" -u "$ROOT/src/evaluate_models.py" \
    --data "$DATA" --modality "$modality" --output "$OUTPUT" \
    --image-size 64 --batch-size 128
done
