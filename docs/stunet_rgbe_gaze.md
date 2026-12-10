# ST-UNet RGBE-Gaze experiment

This is an isolated temporal diffusion method. It does not modify the existing
2D DDPM, ControlNet, or Pix2Pix pipelines.

The ST-UNet implementation is in `ebird/stunet/`. The Docker runner mounts the
host repository at `/app`, so source changes made outside Docker are immediately
available inside the container. Rebuild the image only when changing the
Dockerfile or environment dependencies.

## Model definition

The model consumes ten accumulated-event images and one noisy target frame:

```text
(B, 10, 1, H, W) event window + (B, 1, H, W) noisy target
                         |
                         v
                  3D Space-Time U-Net
                         |
                         v
              predicted noise for one frame
```

The noisy target is repeated along the temporal dimension. The event sequence
and repeated noisy image are processed as a `(B, C, T, H, W)` volume. The model
downsamples spatially and temporally, then selects the last temporal position
to reconstruct one output frame. The temporal bins are assumed to be
non-overlapping, as specified by the experiment protocol.

The first implementation uses `T=10`, a sliding window, and predicts the frame
at the end of each window. Thus consecutive samples are conceptually:

```text
E0 E1 E2 E3 E4 E5 E6 E7 E8 E9   -> Y9
E1 E2 E3 E4 E5 E6 E7 E8 E9 E10  -> Y10
```

## Temporal manifest

The temporal manifest is different from the ordinary RGBE manifest. Each row
contains ten event paths and one target path:

```text
event_path_0,...,event_path_9,target_path,user,experiment,filename,
sequence_start_frame,sequence_end_frame,split
```

Sequences are constructed independently inside each `(user, experiment)` pair.
They never cross users or experiments. A sequence is only created when the
paired frame indices are consecutive. Missing target/event pairs are skipped.

## Protocols

The same protocol names as the 2D generalization experiment are supported:

| Protocol | Generic training | Specific training | Validation | Test |
|---|---|---|---|---|
| `reduced` | users 1–50, `exp1`, stride 5 | users 51–66, `exp2`, stride 5 | `exp5`, stride 5 | `exp6`, stride 1 |
| `stride5_all` | users 1–50, `exp1`–`exp4`, stride 5 | users 51–66, `exp1`–`exp4`, stride 5 | `exp5`, stride 5 | `exp6`, stride 1 |
| `full` | users 1–50, `exp1`–`exp4`, stride 1 | users 51–66, `exp1`–`exp4`, stride 1 | `exp5`, stride 1 | `exp6`, stride 1 |

The stride is applied to temporal sequences, not to individual event images.
Users without a usable training experiment are removed from their role.

## Build manifests

Inside the EVDiff container:

```bash
python scripts/build_stunet_manifests.py \
  --protocol reduced \
  --temporal-length 10
```

The output is written to:

```text
/app/Rislab_Event_influence_volume/rgbe-gaze/manifests/
└── generalization-v2-stunet/
    └── reduced/
        ├── generic-1-50/
        │   ├── all.csv
        │   ├── train.csv
        │   ├── val.csv
        │   ├── test.csv
        │   └── protocol_spec.json
        ├── specific-51-66/
        └── summary.json
```

Use `--force` only when intentionally rebuilding an existing manifest.

## Run the complete protocol

The orchestration script prints commands unless `--execute` is provided.

```bash
python scripts/run_stunet_generalization.py \
  --protocol reduced \
  --gpus 0,1,2,3,4,5 \
  --execute
```

This performs:

1. temporal manifest generation;
2. generic image-branch training;
3. generic conditional training initialized from the generic image branch;
4. specific conditional fine-tuning initialized from the generic model.

For a dry run, omit `--execute`. To rebuild manifests:

```bash
python scripts/run_stunet_generalization.py \
  --protocol reduced \
  --gpus 0,1,2,3,4,5 \
  --force-prepare
```

To run only the `stride5_all` or `full` protocol, change `--protocol`.

## Run individual stages

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
torchrun --standalone --nproc_per_node=6 scripts/train_stunet.py \
  --stage image \
  --config configs/rgbe_gaze/stunet/generic_1_50_reduced.yaml

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
torchrun --standalone --nproc_per_node=6 scripts/train_stunet.py \
  --stage conditional \
  --config configs/rgbe_gaze/stunet/generic_1_50_reduced.yaml

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
torchrun --standalone --nproc_per_node=6 scripts/train_stunet.py \
  --stage conditional \
  --config configs/rgbe_gaze/stunet/specific_51_66_reduced.yaml
```

The current temporal configuration uses four samples per GPU and three gradient
accumulation steps. With six GPUs, the nominal effective batch size is 72:
`4 × 6 × 3 = 72`. Each branch is configured for 20 epochs. Adjust the batch
only after checking GPU memory.

## Generate and evaluate samples

For the generic model on `exp6`:

```bash
python scripts/sample_stunet.py \
  --device 1 \
  --config configs/rgbe_gaze/stunet/generic_1_50_reduced.yaml \
  --split test \
  --limit 100

python scripts/evaluate_rgbe_metrics.py \
  --samples-dir /app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/generic-1-50
```

For the specific model:

```bash
python scripts/sample_stunet.py \
  --device 1 \
  --config configs/rgbe_gaze/stunet/specific_51_66_reduced.yaml \
  --split test \
  --limit 100

python scripts/evaluate_rgbe_metrics.py \
  --samples-dir /app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/specific-51-66
```

Each sample directory contains `event_*.png` (the last event bin),
`event_sequence_*.png` (a contact sheet of all ten bins), `generated_*.png`,
and `target_*.png`. The existing metrics script evaluates generated/target
pairs and therefore remains reusable.

## Metrics on train, validation, and test

After the generic and specific conditional checkpoints have been trained, the
following command generates samples and computes MSE, SSIM, and PSNR for all
three manifest splits for both models:

```bash
python scripts/run_stunet_generalization.py \
  --protocol reduced \
  --gpus 0,1,2,3,4,5 \
  --steps metrics \
  --sampling-device 1 \
  --metrics-limit 100 \
  --execute
```

The default evaluates up to 100 samples per split. Use
`--metrics-limit -1` to evaluate every available sequence. To obtain a balanced
quick estimate, add for example `--metrics-samples-per-user 2`.

The summaries are stored at:

```text
/app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/
├── generic-1-50/
│   ├── metrics-train/metrics/summary.json
│   ├── metrics-val/metrics/summary.json
│   └── metrics-test/metrics/summary.json
└── specific-51-66/
    ├── metrics-train/metrics/summary.json
    ├── metrics-val/metrics/summary.json
    └── metrics-test/metrics/summary.json
```

The training logs continue to report diffusion noise-prediction losses for
train and validation. The command above adds reconstruction metrics on actual
generated images for train, validation, and test; test data is never used for
optimization.

## Validation videos for the specific model

The specific manifest contains users 51–66 and uses `exp5` for validation. The
following commands generate all validation reconstructions and then create one
MP4 per available user. Each video frame is arranged horizontally as:

```text
Input (last event frame) | Reconstruction | Target
```

Generate the validation samples:

```bash
python scripts/sample_stunet.py \
  --device 1 \
  --config configs/rgbe_gaze/stunet/specific_51_66_reduced.yaml \
  --split val \
  --limit -1 \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/specific-51-66/validation-video-samples
```

Create the per-user videos:

```bash
python scripts/compose_stunet_videos.py \
  --samples-dir /app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/specific-51-66/validation-video-samples \
  --output-dir /app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/specific-51-66/validation-videos \
  --experiment exp5 \
  --fps 10
```

The MP4 files are written to:

```text
/app/Rislab_Event_influence_volume/rgbe-gaze/samples/generalization-v2-stunet/reduced/specific-51-66/validation-videos/
├── user_51_exp5.mp4
├── user_52_exp5.mp4
└── ...
```

Use `--samples-per-user N` in the sampling command for a shorter preview, or
replace `--limit -1` with a fixed limit.

## Output isolation

All ST-UNet artifacts use the `generalization-v2-stunet` namespace:

```text
/app/Rislab_Event_influence_volume/rgbe-gaze/
├── manifests/generalization-v2-stunet/
├── runs/generalization-v2-stunet/
└── samples/generalization-v2-stunet/
```

No existing `generalization-v2`, `256-user1`, `512-user1`, Pix2Pix, or other
experiment directories are used by this method.
