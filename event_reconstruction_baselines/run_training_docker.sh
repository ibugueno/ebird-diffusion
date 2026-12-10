#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-ebird-event-reconstruction-training:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-ebird-event-reconstruction-training}"
GPU_ID="${GPU_ID:-0}"
PROCESSED_DIR="${RGBE_PROCESSED_DIR:-/home/ignacio/Projects/UOH/Event-Cameras/dataset/event-based_datasets/processed_data/reconstruction/rgbe-gaze}"
RAW_DIR="${RGBE_RAW_DIR:-/home/ignacio/Projects/UOH/Event-Cameras/dataset/event-based_datasets/raw_data/tracking/rgbe-gaze}"
TRAINING_DATA_DIR="${RGBE_TRAINING_DATA_DIR:-$(pwd)/training_data}"
WEIGHTS_DIR="${BASELINE_WEIGHTS_DIR:-$(pwd)/weights}"
OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-$(pwd)/outputs-training}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${RETRAINING_CODE_DIR:-${SCRIPT_DIR}}"
CODE_MOUNT_MODE="${RETRAINING_CODE_MOUNT_MODE:-ro}"

if [[ "${CODE_MOUNT_MODE}" != "ro" && "${CODE_MOUNT_MODE}" != "rw" ]]; then
    echo "RETRAINING_CODE_MOUNT_MODE must be ro or rw" >&2
    exit 1
fi

for path in "${PROCESSED_DIR}" "${RAW_DIR}" "${CODE_DIR}"; do
    if [[ ! -d "${path}" ]]; then
        echo "Input directory does not exist: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${TRAINING_DATA_DIR}" "${WEIGHTS_DIR}" "${OUTPUT_DIR}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

# The host code directory is bind-mounted. Edit or pull code on the host and
# subsequent Python commands use the updated scripts without rebuilding.
docker run --gpus "device=${GPU_ID}" -it \
    --name "${CONTAINER_NAME}" \
    --shm-size=16g \
    -v "${CODE_DIR}:/app/event_reconstruction_baselines:${CODE_MOUNT_MODE}" \
    -v "${PROCESSED_DIR}:/app/data/processed:ro" \
    -v "${RAW_DIR}:/app/data/raw:ro" \
    -v "${TRAINING_DATA_DIR}:/app/training_data" \
    -v "${WEIGHTS_DIR}:/app/weights:ro" \
    -v "${OUTPUT_DIR}:/app/outputs" \
    "${IMAGE_NAME}" bash

