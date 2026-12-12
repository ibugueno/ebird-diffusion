# RGBE-Gaze retraining: E2VID and ET-Net

This pipeline runs inside the existing eBIRD container. It does not create a
second baseline container and does not modify `third_party/`.

## Reduced protocol

| Role | Users | Training | Validation | Test |
| --- | --- | --- | --- | --- |
| Generic | 1--50 | Exp1, every 5th sample | Exp5, every 5th sample | Exp6, every sample |
| Specific | 51--66 | Exp1, every 5th sample | Exp5, every 5th sample | Exp6, every sample |

The specific model is initialized from the generic RGBE-Gaze checkpoint. Exp2
is not used. Users without valid Exp1 data are excluded and listed in
`protocol.json`.

## Existing eBIRD container and persistent code

Use the parent eBIRD Dockerfile and `run_docker.sh`:

```bash
cd /home/ignacio/Projects/UOH/Event-Cameras/methods/reconstruction/ebird-diffusion
docker build -t ignacio_event_ebird .
```

The root `run_docker.sh` mounts the repository at `/app`, so host edits or a
`git pull` are immediately visible. A running Python process must be stopped
and relaunched to load changed code, but the container itself does not need to
be restarted.

To expose raw RGBE-Gaze data:

```bash
RGBE_RAW_DATA_DIR=/path/on/server/raw_data/tracking/rgbe-gaze \
./run_docker.sh
```

Inside the container:

```text
/app/Rislab_Event_influence_volume/dataset/rgbe-gaze  processed data
/app/Rislab_Event_influence_volume/raw_data           raw event data
/app/Rislab_Event_influence_volume/rgbe-gaze          generated data/output
```

`h5py` is included in `environment.yml` because ET-Net uses HDF5.

## Generate manifests and native data

Run inside the existing eBIRD container. Conversion is CPU-only.

### E2VID

```bash
cd /app
python event_reconstruction_baselines/retraining/prepare_rgbe_training_data.py \
  --processed-root /app/Rislab_Event_influence_volume/dataset/rgbe-gaze \
  --raw-root /app/Rislab_Event_influence_volume/raw_data \
  --output-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --protocol reduced --roles both --method e2vid
```

### ET-Net

```bash
python event_reconstruction_baselines/retraining/prepare_rgbe_training_data.py \
  --processed-root /app/Rislab_Event_influence_volume/dataset/rgbe-gaze \
  --raw-root /app/Rislab_Event_influence_volume/raw_data \
  --output-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/etnet \
  --protocol reduced --roles both --method etnet
```

Each method receives independent manifests:

```text
training_data/reduced/<method>/generic/{manifest,train,val,test}.csv
training_data/reduced/<method>/specific/{manifest,train,val,test}.csv
```

Validate them:

```bash
python event_reconstruction_baselines/retraining/validate_rgbe_training_data.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --roles both --method e2vid

python event_reconstruction_baselines/retraining/validate_rgbe_training_data.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/etnet \
  --roles both --method etnet
```

Do not use `--overwrite` unless intentionally regenerating that method's data.

### E2VID format check

The generated E2VID stream is compatible with the official text reader. Each
`events.txt` contains a two-integer header followed by four whitespace-separated
columns:

```text
512 512
timestamp_seconds x_pixel y_pixel polarity
```

The timestamps are in seconds, coordinates are integer pixels in `[0, 511]`,
and polarity is `-1` or `+1`. The trainer then converts each manifest interval
into a five-bin signed voxel grid and applies nonzero-value normalization.

### Optional E2VID data cache

The text streams are portable but expensive to parse at the start of every
epoch. Create adjacent compressed `events.npz` files once on the CPU; the
original `events.txt` files are preserved:

```bash
python event_reconstruction_baselines/retraining/cache_e2vid.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --roles generic specific
```

The command writes `e2vid_cache_summary.json`, including the total text size,
compressed size, and compression ratio. It does not alter the manifests or
delete the text streams. Re-run with `--overwrite` only when the text streams
have changed.

The trainer uses the event cache only when explicitly requested. The target
cache is a bounded in-memory LRU of decoded `uint8` images; it avoids repeated
PNG decoding without expanding the whole dataset into float tensors:

```bash
--use-npz-cache --target-cache-size 20000
```

At 512x512, `20000` decoded grayscale images use approximately 5 GiB of RAM.
Use a smaller value, or `0` to disable the target cache, if host memory is
limited. For a cache to produce hits across epochs, it must be large enough to
hold the train/validation working set.

Do not precompute every voxel grid at 512x512: five float32 bins require about
5 MiB per sample, which would make the full RGBE-Gaze export unnecessarily
large. Voxel grids remain generated on demand.

### Smoke test before a full conversion

The full reduced export writes one complete event stream per user/experiment
and can require substantial storage. First export one user and only five target
rows per sequence into a separate directory:

```bash
python event_reconstruction_baselines/retraining/prepare_rgbe_training_data.py \
  --processed-root /app/Rislab_Event_influence_volume/dataset/rgbe-gaze \
  --raw-root /app/Rislab_Event_influence_volume/raw_data \
  --output-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid \
  --protocol reduced \
  --generic-users user_1 \
  --roles generic \
  --method e2vid \
  --max-samples-per-sequence 5 \
  --overwrite
```

This produces only `user_1/exp1`, `user_1/exp5`, and `user_1/exp6`, truncates
each exported stream at the last selected target interval, and keeps the
generated files separate from `training_data/reduced/`.

Inspect the native stream and manifest:

```bash
head -3 /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid/generic/e2vid_512/user_1/exp1/events.txt
cat /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid/summary.json
wc -l /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid/generic/*.csv
```

Validate the smoke dataset:

```bash
python event_reconstruction_baselines/retraining/validate_rgbe_training_data.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid \
  --roles generic \
  --method e2vid
```

If the official E2VID checkpoint is available, run one GPU epoch to validate
the loader, voxelization, recurrent state, and target dimensions:

```bash
CUDA_VISIBLE_DEVICES=0 python \
  event_reconstruction_baselines/retraining/train_e2vid.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/smoke/e2vid \
  --role generic \
  --checkpoint /app/Rislab_Event_influence_volume/weights/E2VID_lightweight.pth.tar \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/smoke/e2vid \
  --device 0 \
  --epochs 1
```

Only after this succeeds should the full `training_data/reduced/e2vid` export be
started.

## Fine-tune E2VID on GPU 0

Put `E2VID_lightweight.pth.tar` at
`/app/Rislab_Event_influence_volume/weights/E2VID_lightweight.pth.tar`.

Generic model:

```bash
python event_reconstruction_baselines/retraining/train_e2vid.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --role generic \
  --checkpoint /app/Rislab_Event_influence_volume/weights/E2VID_lightweight.pth.tar \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/e2vid/reduced/generic \
  --device 0 --epochs 40 \
  --use-npz-cache --target-cache-size 20000
```

Specific model:

```bash
python event_reconstruction_baselines/retraining/train_e2vid.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --role specific \
  --checkpoint /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/e2vid/reduced/generic/checkpoints/best.pt \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/e2vid/reduced/specific \
  --device 0 --epochs 40 \
  --use-npz-cache --target-cache-size 20000
```

## Fine-tune ET-Net on GPU 0

Put `etnet_checkpoint.pth` at
`/app/Rislab_Event_influence_volume/weights/etnet_checkpoint.pth`.

Generic model:

```bash
python event_reconstruction_baselines/retraining/train_etnet.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/etnet \
  --role generic \
  --checkpoint /app/Rislab_Event_influence_volume/weights/etnet_checkpoint.pth \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/etnet/reduced/generic \
  --device 0 --epochs 40
```

Specific model:

```bash
python event_reconstruction_baselines/retraining/train_etnet.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/etnet \
  --role specific \
  --checkpoint /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/etnet/reduced/generic/checkpoints/best.pt \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/etnet/reduced/specific \
  --device 0 --epochs 40
```

Official checkpoints initialize only the generic models; generic RGBE-Gaze
checkpoints initialize the specific models. They are not used by eBIRD.
Training outputs are stored under the mounted
`Rislab_Event_influence_volume/rgbe-gaze/retraining/` directory. Each run
writes `epoch_metrics.csv`, `best.pt`, `last.pt`, and snapshots every five
epochs. Resume is supported with `--resume`.

