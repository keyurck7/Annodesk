#!/usr/bin/env bash
# Train the progressive-resolution COCO recipe and evaluate the best checkpoint.
set -euo pipefail
if [[ $# -lt 5 || $# -gt 6 ]]; then
    echo "Usage: bash scripts/run_quality_coco.sh DATA RUN EPOCHS MIDDLE_EPOCHS FINAL_EPOCHS [--resume]" >&2
    exit 2
fi
data=$1
run=$2
epochs=$3
middle=$4
final=$5
shift 5
if [[ $# == 1 && $1 != --resume ]]; then
    echo "The optional argument is --resume" >&2
    exit 2
fi
mkdir -p "$run"
exec 8>"$run/.workflow.lock"
flock -n 8 || { echo "The workflow is already active in this directory" >&2; exit 1; }

py=${ANNODESK_PYTHON:-python}
export ANNODESK_PYTHON="$py"
bash scripts/run_coco_gpu.sh "$data" "$run" \
    --quality-recipe --semantic-backbone --p2 --p2-channels 48 --width 128 \
    --photo-augment --initial-size 512 --middle-size 640 --size 768 \
    --epochs "$epochs" --middle-epochs "$middle" --final-epochs "$final" \
    --batch 48 --lr 0.00045 --seed 27 --workers 12 --validate-every 4 --log-every 50 "$@"
"$py" -m annodesk_detector.robustness "$data" "$run/best.pt" "$run/robustness" \
    --images 5000 --batch 24 --workers 12 --save-predictions
