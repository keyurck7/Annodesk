#!/usr/bin/env bash
set -euo pipefail

data_root=${1:-data/coco2017}
run_root=${2:-runs/coco2017-scratch}
if (( $# >= 2 )); then
  shift 2
elif (( $# == 1 )); then
  shift
fi
mkdir -p "$run_root"

# Keep one process per run directory even across multiple terminals.
exec 9>"$run_root/.train.lock"
flock -n 9 || { echo "This run already has an active training process." >&2; exit 1; }

annodesk_python=${ANNODESK_PYTHON:-python}
"$annodesk_python" -c 'import torch; assert torch.cuda.is_available(), "Start a Data Lab GPU node first"; print(torch.cuda.get_device_name())'
if [[ ! -s "$data_root/index-provenance.json" ]]; then
  bash scripts/fetch_coco2017.sh "$data_root"
fi
"$annodesk_python" -m annodesk_detector.coco_train train "$data_root" "$run_root" "$@" 2>&1 | tee -a "$run_root/train.log"
