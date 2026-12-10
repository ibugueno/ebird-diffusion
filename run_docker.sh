#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker rm -fv ignacio_event_ebird 2>/dev/null || true

docker run -it \
  --gpus '"device=0,1,2,3,4,5"' \
  --name ignacio_event_ebird \
  -v "${REPO_ROOT}:/app" \
  -v /home/ignacio.bugueno/cachefs/event_reconstruction/output/ebird:/app/Rislab_Event_influence_volume \
  -v /home/ignacio.bugueno/cachefs/datasets/processed_data/reconstruction:/app/Rislab_Event_influence_volume/dataset:ro \
  ignacio_event_ebird
