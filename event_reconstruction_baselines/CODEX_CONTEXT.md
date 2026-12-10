# Codex context: E2VID and ET-Net on RGBE-Gaze

## Repository

Working directory:

```text
/home/ignacio/Projects/UOH/Event-Cameras/methods/reconstruction/ebird-diffusion/event_reconstruction_baselines
```

This is a vendored comparison package. The parent eBIRD implementation must
not be changed when running these baselines.

## Goal

Run pretrained E2VID and ET-Net on the same RGBE-Gaze face-centered validation
data used to evaluate eBIRD (Pix2Pix, DDPM generic and DDPM specific). The
original baseline wrappers perform inference only; an isolated RGBE-Gaze
fine-tuning adapter is documented below under `retraining/`.

## Source revisions

- E2VID: `uzh-rpg/rpg_e2vid`, commit
  `d0a7c005f460f2422f2a4bf605f70820ea7a1e5f`.
- ET-Net: `WarranWeng/ET-Net`, commit
  `3806acdf27d3534498f9e49c38a93b1de12d9b93`.

## Data contract

The dataset-preparation repository exports `exp5` validation data with no
stride. For the specific-user protocol, the selected users are 51--66. The
export uses the existing RGBE-Gaze bounding boxes as an oracle and remaps raw
Prophesee events into a fixed square sequence ROI. It preserves one continuous
stream per user/experiment.

Required paths inside the container:

```text
/app/data/manifest.csv
/app/data/e2vid_firenet_512/user_*/exp5/events.txt
/app/data/etnet_256/user_*/exp5/events.h5
/app/data/targets_512/user_*/exp5/*.png
```

E2VID and FireNet-style text streams use a `width height` header followed by
`timestamp_seconds x y polarity`, with signed polarity. ET-Net uses HDF5
datasets `events/xs`, `events/ys`, `events/ts`, `events/ps` and synchronized
`images/imageXXXXXXXXX` datasets. The ET-Net export is 256x256; E2VID is
512x512.

## Docker lifecycle

1. Build the parent eBIRD image from the repository root with
   `docker build -t ignacio_event_ebird .`.
2. Put checkpoints in the writable `Rislab_Event_influence_volume/weights`
   volume and optionally set `RGBE_RAW_DATA_DIR` before `./run_docker.sh`.
3. Inside Bash, run the inference or retraining commands documented in the
   parent package's `event_reconstruction_baselines/RETRAINING.md`.
4. The repository is mounted at `/app`; a host-side edit or `git pull` is
   visible to subsequent Python commands without rebuilding the image.

## What a future Codex agent should not assume

- Building the image does not download checkpoints.
- Starting the container does not run inference automatically; it opens Bash.
- Native output filenames are not guaranteed to equal RGBE-Gaze filenames.
- Metrics require timestamp/frame alignment using `manifest.csv`; do not pair
  files by arbitrary directory order.
- ET-Net outputs must be resized to 512x512 before comparison with eBIRD.

## Retraining package

The `retraining/` directory is an isolated RGBE-Gaze fine-tuning adapter. It
does not edit `third_party/`. `prepare_rgbe_training_data.py` is CPU-only and
implements the reduced protocol with Exp1 training for both generic users
(1--50) and specific users (51--66), Exp5 validation, and Exp6 test. It writes
continuous E2VID text streams, ET-Net HDF5 streams, 512/256 target images, and
row-level manifests. `train_e2vid.py` and `train_etnet.py` fine-tune the
official recurrent architectures with supervised L1 loss, reset state at
sequence boundaries, and detach recurrent state after each target. The
converter supports separate output roots for E2VID and ET-Net, avoiding any
overwrite between `/reduced/e2vid` and `/reduced/etnet`. The
parent eBIRD `Dockerfile` and `run_docker.sh` are used for these jobs. The
repository is bind-mounted at `/app`, so host-side code updates are visible
without rebuilding the image.
