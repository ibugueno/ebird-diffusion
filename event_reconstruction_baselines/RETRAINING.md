# RGBE-Gaze retraining: E2VID and ET-Net

This document describes the separate fine-tuning pipeline for the two
reconstruction baselines.  The existing `scripts/run_e2vid.sh` and
`scripts/run_etnet.sh` remain inference-only.  Nothing under `third_party/` is
modified.

## Reduced protocol

The first experiment reproduces the reduced eBIRD protocol:

| Role | Users | Training | Validation | Test |
| --- | --- | --- | --- | --- |
| Generic | 1--50 | Exp1, every 5th sample | Exp5, every 5th sample | Exp6, every sample |
| Specific | 51--66 | Exp1, every 5th sample | Exp5, every 5th sample | Exp6, every sample |

The specific model is initialized from the generic RGBE-Gaze checkpoint.  Exp2
is not used.  A user without a valid Exp1 manifest is excluded from that role
and listed in `protocol.json`.

The event stream itself remains continuous per `user/experiment`; the stride
only selects supervised target rows.  This is important for the recurrent
state of both methods.

The converter also accepts `--protocol full`, which changes training to
Exp1--Exp4 with no stride while keeping Exp5 validation and Exp6 test. The
commands below intentionally use `reduced` first.

## 1. Build the training image

The training image is separate from the inference image:

```bash
cd /home/ignacio/Projects/UOH/Event-Cameras/methods/reconstruction/ebird-diffusion/event_reconstruction_baselines
./build_training_docker.sh
```

Outside Docker, install the Python packages from
`requirements-training.txt` in an environment that already provides a
compatible PyTorch/CUDA build.

Start an interactive container.  Override the host paths for the machine or
cluster in use:

```bash
GPU_ID=0 \
RGBE_PROCESSED_DIR=/path/to/processed_data/reconstruction/rgbe-gaze \
RGBE_RAW_DIR=/path/to/raw_data/tracking/rgbe-gaze \
RGBE_TRAINING_DATA_DIR=/path/to/rgbe-gaze-training \
BASELINE_WEIGHTS_DIR=/path/to/weights \
BASELINE_OUTPUT_DIR=/path/to/outputs-training \
./run_training_docker.sh
```

The conversion step does not require CUDA, but using this container keeps the
Python and HDF5 versions identical to the training scripts.

### Updating code without rebuilding

`run_training_docker.sh` bind-mounts the host
`event_reconstruction_baselines/` directory at
`/app/event_reconstruction_baselines`. This is the persistent code directory;
the container does not own the source code. A new Python command sees host
edits or a `git pull` immediately. If a training process is already running,
stop and relaunch that process so Python reloads the changed files; restarting
the container is not required. Rebuild only if `Dockerfile.training` or the
dependency files change:

```bash
# Host machine or server
cd /path/to/ebird-diffusion/event_reconstruction_baselines
git pull --ff-only origin develop

RETRAINING_CODE_DIR="$PWD" \
./run_training_docker.sh
```

For a repository checkout in a different location, set
`RETRAINING_CODE_DIR=/absolute/path/to/event_reconstruction_baselines`.
The mount is read-only by default. To edit files from inside the container and
persist those edits back to the host, explicitly use
`RETRAINING_CODE_MOUNT_MODE=rw`.

## 2. Generate native event data

Inside the container, the standard cluster mounts are:

```text
/app/data/processed  -> processed RGBE-Gaze root
/app/data/raw        -> raw RGBE-Gaze project root
/app/training_data   -> writable generated data
/app/weights         -> pretrained checkpoints
/app/outputs         -> writable logs and checkpoints
```

Run the CPU-only conversion:

```bash
python retraining/prepare_rgbe_training_data.py \
  --processed-root /app/data/processed \
  --raw-root /app/data/raw \
  --output-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --protocol reduced \
  --roles both \
  --method e2vid
```

Generate ET-Net data in a separate directory:

```bash
python retraining/prepare_rgbe_training_data.py \
  --processed-root /app/data/processed \
  --raw-root /app/data/raw \
  --output-root /app/training_data/rgbe-gaze/reduced/etnet \
  --protocol reduced \
  --roles both \
  --method etnet
```

If the output already exists, intentionally rebuild it with:

```bash
python retraining/prepare_rgbe_training_data.py \
  --processed-root /app/data/processed \
  --raw-root /app/data/raw \
  --output-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --protocol reduced \
  --roles both \
  --method e2vid \
  --overwrite
```

The script writes:

```text
/app/training_data/rgbe-gaze/reduced/
├── e2vid/
│   ├── summary.json
│   ├── generic/...
│   └── specific/...
└── etnet/
    ├── summary.json
    ├── generic/...
    └── specific/...
```

Validate the generated streams before starting a GPU job:

```bash
python retraining/validate_rgbe_training_data.py \
  --data-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --roles both \
  --method e2vid

python retraining/validate_rgbe_training_data.py \
  --data-root /app/training_data/rgbe-gaze/reduced/etnet \
  --roles both \
  --method etnet
```

E2VID receives a 512x512 continuous text stream and a five-bin signed voxel
grid at training time.  ET-Net receives a 256x256 HDF5 stream and a five-bin
signed voxel grid.  ET-Net targets are resized to 256x256 for its loss; resize
its outputs back to 512x512 before the final RGBE-Gaze metric calculation.

## 3. Fine-tune E2VID

Place the official checkpoint at `/app/weights/E2VID_lightweight.pth.tar`.
The generic model is trained first:

```bash
python retraining/train_e2vid.py \
  --data-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --role generic \
  --checkpoint /app/weights/E2VID_lightweight.pth.tar \
  --output-dir /app/outputs/e2vid/reduced/generic \
  --device 0 \
  --epochs 40
```

Initialize the specific users from the generic RGBE-Gaze checkpoint:

```bash
python retraining/train_e2vid.py \
  --data-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --role specific \
  --checkpoint /app/outputs/e2vid/reduced/generic/checkpoints/best.pt \
  --output-dir /app/outputs/e2vid/reduced/specific \
  --device 0 \
  --epochs 40
```

The trainer writes `epoch_metrics.csv`, `checkpoints/best.pt`,
`checkpoints/last.pt`, and snapshots every five epochs.  It supports resume:

```bash
python retraining/train_e2vid.py \
  --data-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --role generic \
  --resume /app/outputs/e2vid/reduced/generic/checkpoints/last.pt \
  --output-dir /app/outputs/e2vid/reduced/generic \
  --device 0 \
  --epochs 40
```

## 4. Fine-tune ET-Net

Place the official ET-Net checkpoint at `/app/weights/etnet_checkpoint.pth`.
The ET-Net input resolution is kept at 256x256 to match the released model
configuration:

```bash
python retraining/train_etnet.py \
  --data-root /app/training_data/rgbe-gaze/reduced/etnet \
  --role generic \
  --checkpoint /app/weights/etnet_checkpoint.pth \
  --output-dir /app/outputs/etnet/reduced/generic \
  --device 0 \
  --epochs 40
```

Then fine-tune the specific model from the generic checkpoint:

```bash
python retraining/train_etnet.py \
  --data-root /app/training_data/rgbe-gaze/reduced/etnet \
  --role specific \
  --checkpoint /app/outputs/etnet/reduced/generic/checkpoints/best.pt \
  --output-dir /app/outputs/etnet/reduced/specific \
  --device 0 \
  --epochs 40
```

Resume works in the same way as E2VID, using `--resume` and the existing
output directory.

## Important scope and limitations

These scripts are RGBE-Gaze fine-tuning adapters around the official model
architectures.  They use supervised L1 reconstruction loss so that both
methods can be trained on the same face-cropped targets.  They do not claim to
reproduce every dataset-specific loss used in the original ET-Net training
code (for example, optional perceptual, optical-flow, or temporal losses).
Those losses should be added only after this reduced smoke run is verified.

The current package still reports pretrained inference separately as protocol
`E`.  These runs should be reported as `T + E` and must use the same ROI,
users, experiment splits, and metric resizing as eBIRD.

## Command recipes by environment

### Local host, without Docker

Use an environment with a compatible PyTorch installation:

```bash
cd /home/ignacio/Projects/UOH/Event-Cameras/methods/reconstruction/ebird-diffusion/event_reconstruction_baselines
python -m pip install -r requirements-training.txt

python retraining/prepare_rgbe_training_data.py \
  --processed-root /path/to/processed_data/reconstruction/rgbe-gaze \
  --raw-root /path/to/raw_data/tracking/rgbe-gaze \
  --output-root /path/to/training_data/rgbe-gaze/reduced/e2vid \
  --protocol reduced --roles both --method e2vid

python retraining/prepare_rgbe_training_data.py \
  --processed-root /path/to/processed_data/reconstruction/rgbe-gaze \
  --raw-root /path/to/raw_data/tracking/rgbe-gaze \
  --output-root /path/to/training_data/rgbe-gaze/reduced/etnet \
  --protocol reduced --roles both --method etnet
```

The conversion commands are CPU-only. Training can then be launched directly
with the E2VID and ET-Net commands in sections 3 and 4.

### Server host, launching the development container

Build once:

```bash
cd /path/to/ebird-diffusion/event_reconstruction_baselines
./build_training_docker.sh
```

Then launch with the host paths that contain the processed and raw data:

```bash
GPU_ID=0 \
RETRAINING_CODE_DIR="$PWD" \
RGBE_PROCESSED_DIR=/path/on/server/processed_data/reconstruction/rgbe-gaze \
RGBE_RAW_DIR=/path/on/server/raw_data/tracking/rgbe-gaze \
RGBE_TRAINING_DATA_DIR=/path/on/server/ebird_training_data \
BASELINE_WEIGHTS_DIR=/path/on/server/ebird_weights \
BASELINE_OUTPUT_DIR=/path/on/server/ebird_training_outputs \
./run_training_docker.sh
```

After a code edit or `git pull`, simply run the next Python command. Do not
rebuild unless dependencies or `Dockerfile.training` changed.

### Inside the container

The following commands use the mounts created by `run_training_docker.sh`:

```bash
cd /app/event_reconstruction_baselines

python retraining/prepare_rgbe_training_data.py \
  --processed-root /app/data/processed \
  --raw-root /app/data/raw \
  --output-root /app/training_data/rgbe-gaze/reduced/e2vid \
  --protocol reduced --roles both --method e2vid

python retraining/prepare_rgbe_training_data.py \
  --processed-root /app/data/processed \
  --raw-root /app/data/raw \
  --output-root /app/training_data/rgbe-gaze/reduced/etnet \
  --protocol reduced --roles both --method etnet
```

Then run the generic fine-tuning command first, followed by the specific
fine-tuning command initialized from its `best.pt`. The E2VID and ET-Net
commands in sections 3 and 4 are ready to paste inside this container.

