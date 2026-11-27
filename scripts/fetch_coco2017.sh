#!/usr/bin/env bash
set -euo pipefail

data_root=${1:-data/coco2017}
mkdir -p "$data_root"
exec 8>"$data_root/.download.lock"
flock 8
base=https://s3.amazonaws.com/images.cocodataset.org

fetch() {
  local source_path="$1"
  local checksum="$2"
  local name="${source_path##*/}"
  local destination="$data_root/$name"
  if [[ -f "$destination" ]]; then
    printf '%s  %s\n' "$checksum" "$destination" | sha256sum --check -
    return
  fi
  curl --fail --location --show-error --retry 5 --connect-timeout 25 \
    --continue-at - --output "$destination.part" "$base/$source_path"
  printf '%s  %s\n' "$checksum" "$destination.part" | sha256sum --check -
  mv -- "$destination.part" "$destination"
}

fetch annotations/annotations_trainval2017.zip 113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268
fetch zips/val2017.zip 4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05
fetch zips/train2017.zip 69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929
"${ANNODESK_PYTHON:-python}" -m annodesk_detector.coco "$data_root"
