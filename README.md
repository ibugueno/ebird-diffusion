# Ebird Diffusion

Conditional DDPM reconstruction of grayscale face images from accumulated event
representations. The current implementation supports RGBE-Gaze at 512x512,
single-GPU device selection, AMP, gradient checkpointing, and multi-GPU DDP.

This repository derives from Fabian Valderrama's `Ebird_MNIST` work. The
`fv-mnist` branch preserves that version, while `develop` contains the Docker
environment and the modular RGBE-Gaze pipeline. The archived MNIST code remains
under `src/`.

## Pipeline

1. Build paired target/event manifests.
2. Train the unconditional image DDPM.
3. Freeze the image branch and train event conditioning.
4. Reconstruct held-out targets and evaluate MSE, SSIM, and PSNR.

The image branch can also be inspected independently with
`scripts/sample_image_branch.py`, which generates unconditional examples and a
PNG grid from its best checkpoint.

## Server requirements

- Docker Engine.
- NVIDIA GPU and driver compatible with CUDA 12.1.
- NVIDIA Container Toolkit.
- Storage for datasets, checkpoints, logs, and generated samples.

The image uses Ubuntu 20.04, Python 3.10, Miniforge, PyTorch 2.1, and CUDA 12.1.
It starts Bash by default and does not launch training automatically.

## Build and run

```bash
docker build -t ignacio_event_ebird .
./run_docker.sh
```

The script mounts:

| Host | Container | Purpose |
|---|---|---|
| Repository directory containing `run_docker.sh` | `/app` | Live source code and Git working tree |
| `/home/ignacio.bugueno/cachefs/datasets/processed_data/reconstruction` | `/app/Rislab_Event_influence_volume/dataset` | Read-only input data |
| `/home/ignacio.bugueno/cachefs/event_reconstruction/output/ebird` | `/app/Rislab_Event_influence_volume` | Checkpoints, logs, samples, and reports |

The repository mount means that host-side edits and `git pull` operations are
visible inside `/app` immediately; rebuilding the image is only required after
changing the Dockerfile or Python dependencies. Edit only the host-side paths
in `run_docker.sh` when moving to another server. The container exposes GPUs
0–5. Use `--device` for one GPU or `CUDA_VISIBLE_DEVICES` with `torchrun` for
DDP.

## RGBE-Gaze data

```text
/app/Rislab_Event_influence_volume/dataset/rgbe-gaze/
├── gray_frames/
│   └── user_N/expM/*.png
└── event_accumulate_frames/
    └── user_N/expM/*.png
```

A target and its event representation must share the same relative path and
filename. Unpaired files are ignored by default and reported by the manifest
builder. Input PNG files may remain at 512x512; the loader resizes them in
memory to the configured model resolution.

For the exact `user_1` split, the successful five-level 512x512 baseline,
sampling, evaluation, and the optional six-level V2 experiment, follow
[docs/server_workflow.md](docs/server_workflow.md). Design and metric details
are documented in [docs/rgbe_gaze.md](docs/rgbe_gaze.md).

An isolated temporal diffusion experiment based on a 3D Space-Time U-Net is
documented in [docs/stunet_rgbe_gaze.md](docs/stunet_rgbe_gaze.md). It builds
ten-frame temporal manifests and writes all artifacts under the separate
`generalization-v2-stunet` namespace; the existing 2D methods are unchanged.

## Smoke test

Test the environment and both model branches without a real dataset:

```bash
python tests/smoke_test.py --device cuda
```

The JSON report is saved under
`/app/Rislab_Event_influence_volume/smoke_test/`, which persists through the
host output mount.

## Legacy MNIST workflow

The original MNIST/N-MNIST implementation is preserved under `src/` and has not
been translated or refactored. Its stage commands are listed in
`readme_help.txt`.

## License

This repository retains the GNU General Public License v3 from `Ebird_MNIST`.
See `LICENSE` for its terms.
