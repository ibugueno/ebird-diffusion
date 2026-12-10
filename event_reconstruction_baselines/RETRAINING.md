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
  --device 0 --epochs 40
```

Specific model:

```bash
python event_reconstruction_baselines/retraining/train_e2vid.py \
  --data-root /app/Rislab_Event_influence_volume/rgbe-gaze/training_data/reduced/e2vid \
  --role specific \
  --checkpoint /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/e2vid/reduced/generic/checkpoints/best.pt \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/retraining/e2vid/reduced/specific \
  --device 0 --epochs 40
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

