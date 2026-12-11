#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ebird.config import load_config, require_sections
from ebird.data import RGBEGazeDataset
from ebird.diffusion import LinearNoiseScheduler
from ebird.models.conditional import conditional_from_config
from ebird.models.unet import unet_from_config


def _balanced_sample_indices(
    rows: list[dict[str, str]], samples_per_user: int
) -> list[int]:
    indices_by_user: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        user_indices = indices_by_user.setdefault(row["user"], [])
        if len(user_indices) < samples_per_user:
            user_indices.append(index)
    return [
        user_indices[offset]
        for offset in range(samples_per_user)
        for user_indices in indices_by_user.values()
        if offset < len(user_indices)
    ]


def _load_model(
    config: dict,
    device: torch.device,
    base_checkpoint_path: Path,
    conditional_checkpoint_path: Path,
):
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Base checkpoint does not exist: {base_checkpoint_path}"
        )
    if not conditional_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Conditional checkpoint does not exist: {conditional_checkpoint_path}"
        )
    base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
    base = unet_from_config(config["model"])
    base.load_state_dict(base_checkpoint["model_state_dict"])
    model = conditional_from_config(base, config["model"])
    conditional_checkpoint = torch.load(
        conditional_checkpoint_path, map_location="cpu"
    )
    model.control.load_state_dict(conditional_checkpoint["control_state_dict"])
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Conditional RGBE-Gaze generation")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, help="Random seed used for diffusion noise")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--conditional-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Use an explicit manifest instead of the config split manifest",
    )
    parser.add_argument(
        "--samples-per-user",
        type=int,
        help="Select at most this many samples per user before applying --limit",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        help="Manifest split to reconstruct; defaults to sampling.split",
    )
    parser.add_argument(
        "--device",
        type=int,
        help="CUDA index to use; defaults to cuda:0",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    require_sections(config, "data", "model", "diffusion", "training", "sampling")
    sampling = config["sampling"]
    split = args.split or sampling.get("split", "test")
    manifest_path = args.manifest or (
        Path(config["data"]["manifest_dir"]) / f"{split}.csv"
    )
    full_dataset = RGBEGazeDataset(
        manifest_path,
        config["data"]["dataset_root"],
        resolution=config["model"]["image_size"],
        include_condition=True,
    )
    dataset = full_dataset
    if args.samples_per_user is not None:
        if args.samples_per_user < 1:
            raise ValueError("--samples-per-user must be at least 1")
        selected_indices = _balanced_sample_indices(
            full_dataset.rows, args.samples_per_user
        )
        dataset = Subset(full_dataset, selected_indices)
    loader = DataLoader(dataset, batch_size=int(sampling.get("batch_size", 1)))
    if torch.cuda.is_available():
        device_index = args.device if args.device is not None else 0
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise ValueError(
                f"GPU cuda:{device_index} is unavailable; "
                f"PyTorch detects {torch.cuda.device_count()} GPUs"
            )
        device = torch.device("cuda", device_index)
        torch.cuda.set_device(device)
    elif args.device is not None:
        raise RuntimeError("--device was provided, but CUDA is unavailable")
    else:
        device = torch.device("cpu")
    base_checkpoint_path = args.base_checkpoint or Path(
        config["training"]["base_checkpoint"]
    )
    conditional_checkpoint_path = args.conditional_checkpoint or Path(
        config["training"]["conditional_checkpoint"]
    )
    model = _load_model(
        config,
        device,
        base_checkpoint_path,
        conditional_checkpoint_path,
    )
    scheduler = LinearNoiseScheduler(**config["diffusion"])
    output_root = args.output_dir or Path(sampling["output_dir"])
    seed = args.seed if args.seed is not None else int(sampling.get("seed", 44))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    configured_limit = args.limit if args.limit is not None else sampling.get("limit")
    limit = (
        len(dataset)
        if configured_limit is None or int(configured_limit) < 0
        else int(configured_limit)
    )
    generated = 0
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sampling_metadata.json").write_text(
        json.dumps(
            {
                "base_checkpoint": str(base_checkpoint_path),
                "conditional_checkpoint": str(conditional_checkpoint_path),
                "config": str(args.config),
                "seed": seed,
                "split": split,
                "samples_per_user": args.samples_per_user,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with torch.inference_mode():
        for batch in loader:
            condition = batch["condition"].to(device)
            current = torch.randn_like(condition)
            for timestep in tqdm(
                reversed(range(scheduler.num_timesteps)),
                total=scheduler.num_timesteps,
                desc=f"batch {generated}",
                leave=False,
            ):
                timesteps = torch.full(
                    (condition.shape[0],), timestep, device=device, dtype=torch.long
                )
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    predicted_noise = model(current, condition, timesteps)
                current, _ = scheduler.sample_previous(current, predicted_noise, timesteps)

            for index in range(current.shape[0]):
                if generated >= limit:
                    break
                sample_dir = (
                    output_root
                    / batch["user"][index]
                    / batch["experiment"][index]
                )
                filename = batch["filename"][index]
                sample_dir.mkdir(parents=True, exist_ok=True)
                save_image(
                    (current[index].cpu() + 1) / 2,
                    sample_dir / f"generated_{filename}",
                )
                save_image(
                    (batch["target"][index] + 1) / 2,
                    sample_dir / f"target_{filename}",
                )
                save_image(
                    (batch["condition"][index] + 1) / 2,
                    sample_dir / f"event_{filename}",
                )
                generated += 1
            if generated >= limit:
                break
    print(f"Generated {generated} samples in {output_root}")


if __name__ == "__main__":
    main()
