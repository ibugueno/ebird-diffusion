#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from ebird.stunet.data import build_temporal_manifests


DATASET_ROOT = Path("/app/Rislab_Event_influence_volume/dataset/rgbe-gaze")
OUTPUT_ROOT = Path("/app/Rislab_Event_influence_volume/rgbe-gaze/manifests/generalization-v2-stunet")


def _protocol(name: str) -> dict[str, object]:
    if name == "reduced":
        return {
            "generic_train_experiments": ["exp1"],
            "specific_train_experiments": ["exp2"],
            "train_stride": 5,
            "val_stride": 5,
        }
    if name == "stride5_all":
        return {
            "generic_train_experiments": ["exp1", "exp2", "exp3", "exp4"],
            "specific_train_experiments": ["exp1", "exp2", "exp3", "exp4"],
            "train_stride": 5,
            "val_stride": 5,
        }
    if name == "full":
        return {
            "generic_train_experiments": ["exp1", "exp2", "exp3", "exp4"],
            "specific_train_experiments": ["exp1", "exp2", "exp3", "exp4"],
            "train_stride": 1,
            "val_stride": 1,
        }
    raise ValueError(f"Unknown protocol: {name}")


def _users(first: int, last: int) -> list[str]:
    return [f"user_{index}" for index in range(first, last + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build temporal ST-UNet RGBE-Gaze manifests")
    parser.add_argument("--protocol", choices=("reduced", "stride5_all", "full"), default="reduced")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--temporal-length", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="Overwrite existing temporal manifests")
    args = parser.parse_args()

    settings = _protocol(args.protocol)
    protocol_root = args.output_root / args.protocol
    jobs = (
        ("generic-1-50", _users(1, 50), settings["generic_train_experiments"]),
        ("specific-51-66", _users(51, 66), settings["specific_train_experiments"]),
    )
    report: dict[str, object] = {"protocol": args.protocol, "temporal_length": args.temporal_length}
    for name, users, train_experiments in jobs:
        output_dir = protocol_root / name
        if (output_dir / "all.csv").is_file() and not args.force:
            raise FileExistsError(f"Manifest already exists: {output_dir}. Use --force to rebuild it.")
        counts = build_temporal_manifests(
            args.dataset_root,
            output_dir,
            temporal_length=args.temporal_length,
            include_users=users,
            train_experiments=train_experiments,
            val_experiments=["exp5"],
            test_experiments=["exp6"],
            train_stride=int(settings["train_stride"]),
            val_stride=int(settings["val_stride"]),
            test_stride=1,
            drop_users_without_train=True,
        )
        spec = {
            "method": "st_unet",
            "protocol": args.protocol,
            "role": name,
            "temporal_length": args.temporal_length,
            "users": users,
            "train_experiments": list(train_experiments),
            "val_experiments": ["exp5"],
            "test_experiments": ["exp6"],
            "train_stride": int(settings["train_stride"]),
            "val_stride": int(settings["val_stride"]),
            "test_stride": 1,
            "window_policy": "sliding_window_targeted_at_last_frame",
            "assume_non_overlapping_event_bins": True,
        }
        (output_dir / "protocol_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        report[name] = counts
        print(f"Prepared {name}: {json.dumps(counts, sort_keys=True)}")
    protocol_root.mkdir(parents=True, exist_ok=True)
    (protocol_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Protocol summary: {protocol_root / 'summary.json'}")


if __name__ == "__main__":
    main()
