#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DATA_DIR="${RGBE_RAW_DATA_DIR:-}"

DOCKER_MOUNTS=(
  -v "${REPO_ROOT}:/app"
  -v "/home/ignacio.bugueno/cachefs/event_reconstruction/output/ebird:/app/Rislab_Event_influence_volume"
  -v "/home/ignacio.bugueno/cachefs/datasets/processed_data/reconstruction:/app/Rislab_Event_influence_volume/dataset:ro"
)

if [[ -n "${RAW_DATA_DIR}" ]]; then
  if [[ ! -d "${RAW_DATA_DIR}" ]]; then
    echo "RGBE_RAW_DATA_DIR does not exist: ${RAW_DATA_DIR}" >&2
    exit 1
  fi
  DOCKER_MOUNTS+=(
    -v "${RAW_DATA_DIR}:/app/Rislab_Event_influence_volume/raw_data:ro"
  )
fi

docker rm -fv ignacio_event_ebird 2>/dev/null || true

docker run -it \
  --gpus '"device=0,1,2,3,4,5"' \
  --name ignacio_event_ebird \
  "${DOCKER_MOUNTS[@]}" \
  ignacio_event_ebird
