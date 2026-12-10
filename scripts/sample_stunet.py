#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ebird.config import load_config, require_sections
from ebird.diffusion import LinearNoiseScheduler
from ebird.stunet.data import TemporalRGBEGazeDataset
from ebird.stunet.model import st_conditional_from_config, stunet_from_config


def _balanced_sample_indices(rows: list[dict[str, str]], samples_per_user: int) -> list[int]:
    by_user: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_user.setdefault(row["user"], [])
        if len(by_user[row["user"]]) < samples_per_user:
            by_user[row["user"]].append(index)
    return [
        indices[offset]
        for offset in range(samples_per_user)
        for indices in by_user.values()
        if offset < len(indices)
    ]


def _load_model(config: dict, device: torch.device, base_path: Path, conditional_path: Path):
    if not base_path.is_file():
        raise FileNotFoundError(f"Base ST-UNet checkpoint does not exist: {base_path}")
    if not conditional_path.is_file():
        raise FileNotFoundError(f"Conditional ST-UNet checkpoint does not exist: {conditional_path}")
    base = stunet_from_config(config["model"])
    base_checkpoint = torch.load(base_path, map_location="cpu")
    base.load_state_dict(base_checkpoint["model_state_dict"])
    model = st_conditional_from_config(base, config["model"])
    conditional_checkpoint = torch.load(conditional_path, map_location="cpu")
    model.control.load_state_dict(conditional_checkpoint["control_state_dict"])
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RGBE-Gaze reconstructions with ST-UNet")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--samples-per-user", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--conditional-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", type=int, help="CUDA index; defaults to cuda:0")
    args = parser.parse_args()

    config = load_config(args.config)
    require_sections(config, "data", "model", "diffusion", "training", "sampling")
    sampling = config["sampling"]
    split = args.split or sampling.get("split", "test")
    full_dataset = TemporalRGBEGazeDataset(
        Path(config["data"]["manifest_dir"]) / f"{split}.csv",
        config["data"]["dataset_root"],
        resolution=config["model"]["image_size"],
        temporal_length=config["model"]["temporal_length"],
        include_condition=True,
    )
    dataset = full_dataset
    if args.samples_per_user is not None:
        if args.samples_per_user < 1:
            raise ValueError("--samples-per-user must be at least 1")
        dataset = Subset(full_dataset, _balanced_sample_indices(full_dataset.rows, args.samples_per_user))

    loader = DataLoader(dataset, batch_size=int(sampling.get("batch_size", 1)))
    if torch.cuda.is_available():
        device_index = args.device if args.device is not None else 0
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise ValueError(f"GPU cuda:{device_index} is unavailable")
        device = torch.device("cuda", device_index)
        torch.cuda.set_device(device)
    elif args.device is not None:
        raise RuntimeError("--device was provided, but CUDA is unavailable")
    else:
        device = torch.device("cpu")

    base_path = args.base_checkpoint or Path(config["training"]["base_checkpoint"])
    conditional_path = args.conditional_checkpoint or Path(config["training"]["conditional_checkpoint"])
    model = _load_model(config, device, base_path, conditional_path)
    scheduler = LinearNoiseScheduler(**config["diffusion"])
    output_root = args.output_dir or Path(sampling["output_dir"])
    seed = int(args.seed if args.seed is not None else sampling.get("seed", 44))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    configured_limit = args.limit if args.limit is not None else sampling.get("limit")
    limit = len(dataset) if configured_limit is None or int(configured_limit) < 0 else int(configured_limit)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "sampling_metadata.json").write_text(
        json.dumps(
            {
                "method": "st_unet",
                "config": str(args.config),
                "base_checkpoint": str(base_path),
                "conditional_checkpoint": str(conditional_path),
                "split": split,
                "temporal_length": config["model"]["temporal_length"],
                "seed": seed,
                "samples_per_user": args.samples_per_user,
                "limit": limit,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    generated = 0
    with torch.inference_mode():
        for batch in loader:
            condition = batch["condition"].to(device)
            target = batch["target"].to(device)
            current = torch.randn_like(target)
            for timestep in tqdm(
                reversed(range(scheduler.num_timesteps)),
                total=scheduler.num_timesteps,
                desc=f"batch {generated}",
                leave=False,
            ):
                timesteps = torch.full((target.shape[0],), timestep, device=device, dtype=torch.long)
                amp_context = torch.cuda.amp.autocast() if device.type == "cuda" else nullcontext()
                with amp_context:
                    predicted_noise = model(current, condition, timesteps)
                current, _ = scheduler.sample_previous(current, predicted_noise, timesteps)

            for index in range(current.shape[0]):
                if generated >= limit:
                    break
                sample_dir = output_root / batch["user"][index] / batch["experiment"][index]
                filename = batch["filename"][index]
                sample_dir.mkdir(parents=True, exist_ok=True)
                save_image((current[index].cpu() + 1) / 2, sample_dir / f"generated_{filename}")
                save_image((batch["target"][index].cpu() + 1) / 2, sample_dir / f"target_{filename}")
                # Keep the last event bin compatible with the existing triplet tools.
                save_image((batch["condition"][index, -1].cpu() + 1) / 2, sample_dir / f"event_{filename}")
                sequence = batch["condition"][index].cpu().add(1).div(2)
                save_image(
                    make_grid(sequence, nrow=min(5, sequence.shape[0]), padding=2),
                    sample_dir / f"event_sequence_{filename}",
                )
                generated += 1
            if generated >= limit:
                break
    print(f"Generated {generated} ST-UNet samples in {output_root}")


if __name__ == "__main__":
    main()
