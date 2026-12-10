#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOLUME_ROOT = Path("/app/Rislab_Event_influence_volume/rgbe-gaze")
DATASET_ROOT = Path("/app/Rislab_Event_influence_volume/dataset/rgbe-gaze")
CONFIG_ROOT = ROOT / "configs" / "rgbe_gaze" / "stunet"


def _paths(protocol: str) -> dict[str, Path]:
    return {
        "generic_config": CONFIG_ROOT / f"generic_1_50_{protocol}.yaml",
        "specific_config": CONFIG_ROOT / f"specific_51_66_{protocol}.yaml",
        "generic_run": VOLUME_ROOT / "runs" / "generalization-v2-stunet" / protocol / "generic-1-50",
        "specific_run": VOLUME_ROOT / "runs" / "generalization-v2-stunet" / protocol / "specific-51-66",
        "generic_samples": VOLUME_ROOT / "samples" / "generalization-v2-stunet" / protocol / "generic-1-50",
        "specific_samples": VOLUME_ROOT / "samples" / "generalization-v2-stunet" / protocol / "specific-51-66",
    }


def _run(command: list[str], *, execute: bool, env: dict[str, str] | None = None) -> None:
    prefix = ""
    if env:
        prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items()) + " "
    print(prefix + shlex.join(command))
    if execute:
        environment = None
        if env:
            import os

            environment = os.environ.copy()
            environment.update(env)
        subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the isolated ST-UNet RGBE-Gaze protocol")
    parser.add_argument("--protocol", choices=("reduced", "stride5_all", "full"), default="reduced")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=("all", "prepare", "generic-image", "generic-conditional", "specific-conditional", "generic-test", "specific-test"),
        default=["all"],
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--sampling-device", type=int, default=1)
    parser.add_argument("--test-limit", type=int, default=100)
    parser.add_argument("--temporal-length", type=int, default=10)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    paths = _paths(args.protocol)
    steps = ["prepare", "generic-image", "generic-conditional", "specific-conditional"] if "all" in args.steps else args.steps

    if "prepare" in steps:
        command = [
            sys.executable,
            "scripts/build_stunet_manifests.py",
            "--protocol",
            args.protocol,
            "--temporal-length",
            str(args.temporal_length),
            "--dataset-root",
            str(args.dataset_root),
        ]
        if args.force_prepare:
            command.append("--force")
        _run(command, execute=args.execute)

    training_steps = {
        "generic-image": ("image", paths["generic_config"]),
        "generic-conditional": ("conditional", paths["generic_config"]),
        "specific-conditional": ("conditional", paths["specific_config"]),
    }
    gpu_list = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpu_list:
        raise ValueError("At least one GPU is required")
    for step, (stage, config) in training_steps.items():
        if step not in steps:
            continue
        _run(
            [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={len(gpu_list)}",
                "scripts/train_stunet.py",
                "--stage",
                stage,
                "--config",
                str(config),
            ],
            execute=args.execute,
            env={"CUDA_VISIBLE_DEVICES": ",".join(gpu_list)},
        )

    evaluations = {
        "generic-test": ("generic_config", "generic_samples", "generic_run"),
        "specific-test": ("specific_config", "specific_samples", "specific_run"),
    }
    for step, (config_key, sample_key, run_key) in evaluations.items():
        if step not in steps:
            continue
        output_dir = paths[sample_key] / "test-best"
        config = paths[config_key]
        checkpoint = paths[run_key] / "conditional" / "checkpoints" / "best.pt"
        _run(
            [
                sys.executable,
                "scripts/sample_stunet.py",
                "--device",
                str(args.sampling_device),
                "--config",
                str(config),
                "--split",
                "test",
                "--limit",
                str(args.test_limit),
                "--conditional-checkpoint",
                str(checkpoint),
                "--output-dir",
                str(output_dir),
            ],
            execute=args.execute,
        )
        _run(
            [
                sys.executable,
                "scripts/evaluate_rgbe_metrics.py",
                "--samples-dir",
                str(output_dir),
            ],
            execute=args.execute,
        )

    if not args.execute:
        print("Dry run only. Add --execute to run the ST-UNet pipeline.")


if __name__ == "__main__":
    main()
