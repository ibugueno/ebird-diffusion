#!/usr/bin/env python3
"""Prepare reduced RGBE-Gaze streams for E2VID and ET-Net fine-tuning.

This is a CPU-only conversion step.  It reads the processed RGBE-Gaze face
targets and the original Prophesee streams, creates one continuous face-ROI
event stream per ``user/experiment``, and writes split manifests for training.

The reduced protocol implemented here is:

* generic: users 1--50;
* specific: users 51--66;
* training: Exp1, every fifth target sample;
* validation: Exp5, every fifth target sample;
* test: Exp6, every target sample.

The specific model is therefore trained on Exp1 as well.  Exp2 is not used.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import h5py
import numpy as np


def parse_users(value: str) -> set[str]:
    users: set[str] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        match = re.fullmatch(r"(?:user_)?(\d+)\s*-\s*(?:user_)?(\d+)", token)
        if match:
            first, last = int(match.group(1)), int(match.group(2))
            users.update(f"user_{number}" for number in range(first, last + 1))
        else:
            users.add(token if token.startswith("user_") else f"user_{int(token)}")
    if not users:
        raise ValueError("No users were selected")
    return users


def numeric_user_key(value: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", value)
    return (int(match.group(1)) if match else 10**9, value)


def read_metadata(processed_root: Path, experiment: str, users: set[str]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for path in sorted(processed_root.glob(f"metadata_user_*_{experiment}.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                user = (row.get("user") or "").strip()
                if not user:
                    user = path.stem[len("metadata_") :].rsplit("_", 1)[0]
                if not user.startswith("user_"):
                    user = f"user_{int(user)}"
                if user not in users:
                    continue
                row["user"] = user
                row["exp"] = (row.get("exp") or experiment).strip().lower()
                if row["exp"].isdigit():
                    row["exp"] = f"exp{int(row['exp'])}"
                row["frame_index"] = str(int(float(row["frame_index"])))
                for field in (
                    "rgb_timestamp_cpu", "event_t_start", "event_t_end", "bbox_x1",
                    "bbox_y1", "bbox_x2", "bbox_y2",
                ):
                    row[field] = str(float(row[field]))
                grouped[(user, row["exp"])].append(row)
    for key in grouped:
        grouped[key].sort(key=lambda row: (int(row["frame_index"]), row["filename"]))
    return grouped


def find_raw_sequence(raw_root: Path, user: str, experiment: str) -> Path:
    roots = [raw_root]
    if (raw_root / "raw_data").is_dir():
        roots.append(raw_root / "raw_data")
    candidates: list[Path] = []
    for root in roots:
        candidates.extend(
            [root / user / user / experiment, root / user / experiment]
        )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find raw sequence for {user}/{experiment}; tried: "
        + ", ".join(str(path) for path in candidates)
    )


def load_raw_events(sequence_root: Path) -> dict[str, np.ndarray | float | str]:
    event_path = sequence_root / "prophesee" / "event_merge.npz"
    cpu_path = sequence_root / "prophesee" / "event_cpu.txt"
    if not event_path.is_file() or not cpu_path.is_file():
        raise FileNotFoundError(
            f"Expected {event_path} and {cpu_path} for raw RGBE-Gaze events"
        )
    with np.load(event_path) as archive:
        keys = {"t", "x", "y", "p"}
        missing = keys.difference(archive.files)
        if missing:
            raise ValueError(f"{event_path} is missing arrays: {sorted(missing)}")
        t = np.asarray(archive["t"]).reshape(-1)
        x = np.asarray(archive["x"]).reshape(-1)
        y = np.asarray(archive["y"]).reshape(-1)
        polarity = np.asarray(archive["p"]).reshape(-1)
    if not (len(t) == len(x) == len(y) == len(polarity)) or len(t) == 0:
        raise ValueError(f"Invalid event arrays in {event_path}")
    order = np.argsort(t, kind="stable")
    t, x, y, polarity = t[order], x[order], y[order], polarity[order]
    cpu = np.asarray(np.loadtxt(cpu_path)).reshape(-1)
    if cpu.size < 2 or float(t[-1]) <= float(t[0]):
        raise ValueError(f"Cannot map timestamps for {sequence_root}")
    first_cpu, last_cpu = float(cpu[-2]), float(cpu[-1])
    event_seconds = (first_cpu + (t.astype(np.float64) - float(t[0])) *
                     ((last_cpu - first_cpu) / (float(t[-1]) - float(t[0]))) - first_cpu) / 1_000_000.0
    return {
        "t": t,
        "x": x.astype(np.int64),
        "y": y.astype(np.int64),
        "p": ((polarity > 0).astype(np.int8) * 2 - 1),
        "event_seconds": event_seconds,
        "first_cpu": first_cpu,
        "event_path": str(event_path),
    }


def fixed_square_roi(rows: Sequence[dict[str, str]], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(int(float(row["bbox_x1"])) for row in rows))
    y1 = max(0, min(int(float(row["bbox_y1"])) for row in rows))
    x2 = min(width, max(int(float(row["bbox_x2"])) for row in rows))
    y2 = min(height, max(int(float(row["bbox_y2"])) for row in rows))
    side = min(max(x2 - x1, y2 - y1), width, height)
    if side <= 0:
        raise ValueError("Invalid face bounding boxes")
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = min(max(int(round(center_x - side / 2.0)), 0), width - side)
    top = min(max(int(round(center_y - side / 2.0)), 0), height - side)
    return left, top, left + side, top + side


def remap_events(events: dict, roi: tuple[int, int, int, int], size: int) -> dict[str, np.ndarray]:
    x1, y1, x2, y2 = roi
    source_x, source_y = events["x"], events["y"]
    keep = (source_x >= x1) & (source_x < x2) & (source_y >= y1) & (source_y < y2)
    side = float(x2 - x1)
    x = np.clip(np.floor((source_x[keep] - x1) * size / side), 0, size - 1).astype(np.int16)
    y = np.clip(np.floor((source_y[keep] - y1) * size / side), 0, size - 1).astype(np.int16)
    return {
        "x": x,
        "y": y,
        "t": np.asarray(events["t"])[keep],
        "p": np.asarray(events["p"])[keep],
        "event_seconds": np.asarray(events["event_seconds"])[keep],
    }


def interval_indices(events: dict, row: dict[str, str]) -> tuple[int, int]:
    timestamps = np.asarray(events["t"])
    start = int(np.searchsorted(timestamps, float(row["event_t_start"]), side="left"))
    end = int(np.searchsorted(timestamps, float(row["event_t_end"]), side="right"))
    return max(0, min(start, len(timestamps))), max(0, min(end, len(timestamps)))


def write_e2vid_events(path: Path, events: dict, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{size} {size}\n")
        for timestamp, x, y, polarity in zip(
            events["event_seconds"], events["x"], events["y"], events["p"]
        ):
            stream.write(f"{float(timestamp):.9f} {int(x)} {int(y)} {int(polarity)}\n")


def load_gray(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read target image: {path}")
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def write_etnet_h5(path: Path, events: dict, rows: Sequence[dict[str, str]], targets: Sequence[np.ndarray], size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        event_group = handle.create_group("events")
        event_group.create_dataset("xs", data=np.asarray(events["x"], dtype=np.int16), compression="gzip")
        event_group.create_dataset("ys", data=np.asarray(events["y"], dtype=np.int16), compression="gzip")
        event_group.create_dataset("ts", data=np.asarray(events["event_seconds"], dtype=np.float64), compression="gzip")
        event_group.create_dataset("ps", data=((np.asarray(events["p"]) > 0).astype(np.uint8)), compression="gzip")
        images = handle.create_group("images")
        first_timestamp = float(rows[0]["rgb_timestamp_cpu"])
        for index, (row, target) in enumerate(zip(rows, targets)):
            dataset = images.create_dataset(
                f"image{index:09d}", data=load_gray_array(target, size), compression="gzip"
            )
            _, event_end = interval_indices(events, row)
            dataset.attrs["timestamp"] = (float(row["rgb_timestamp_cpu"]) - first_timestamp) / 1_000_000.0
            dataset.attrs["event_idx"] = event_end
        handle.attrs["sensor_resolution"] = np.asarray([size, size], dtype=np.int32)
        handle.attrs["num_events"] = int(len(events["t"]))
        handle.attrs["num_imgs"] = int(len(rows))
        handle.attrs["source"] = "RGBE-Gaze"


def load_gray_array(image: np.ndarray, size: int) -> np.ndarray:
    if image.shape[:2] != (size, size):
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def write_protocol_file(
    output_root: Path,
    protocol: str,
    role: str,
    users: set[str],
    missing_users: set[str],
    method: str,
    max_samples_per_sequence: int | None,
) -> None:
    train_experiments = ["exp1"] if protocol == "reduced" else ["exp1", "exp2", "exp3", "exp4"]
    payload = {
        "protocol": protocol,
        "role": role,
        "method": method,
        "users_requested": sorted(users, key=numeric_user_key),
        "users_without_exp1": sorted(missing_users, key=numeric_user_key),
        "train_experiments": train_experiments,
        "validation_experiments": ["exp5"],
        "test_experiments": ["exp6"],
        "train_stride": 5 if protocol == "reduced" else 1,
        "validation_stride": 5 if protocol == "reduced" else 1,
        "test_stride": 1,
        "specific_model_uses_exp1": True,
        "max_samples_per_sequence": max_samples_per_sequence,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "protocol.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_role(
    processed_root: Path,
    raw_root: Path,
    output_root: Path,
    users: set[str],
    role: str,
    protocol: str,
    method: str,
    sensor_width: int,
    sensor_height: int,
    overwrite: bool,
    max_samples_per_sequence: int | None,
) -> dict[str, int]:
    stride = 5 if protocol == "reduced" else 1
    role_root = output_root / role
    if role_root.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {role_root}; pass --overwrite to regenerate")
    role_root.mkdir(parents=True, exist_ok=True)
    all_manifest_rows: list[dict[str, str]] = []
    missing_exp1: set[str] = set()
    counts = {"train": 0, "val": 0, "test": 0, "sequences": 0}
    available_exp1_users: set[str] = set()
    train_experiments = ["exp1"] if protocol == "reduced" else ["exp1", "exp2", "exp3", "exp4"]
    experiment_jobs = [(experiment, "train", stride) for experiment in train_experiments]
    experiment_jobs.extend([("exp5", "val", stride), ("exp6", "test", 1)])
    for experiment, split, sample_stride in experiment_jobs:
        grouped = read_metadata(processed_root, experiment, users)
        for (user, exp), rows in sorted(grouped.items(), key=lambda item: (numeric_user_key(item[0][0]), item[0][0], item[0][1])):
            rows = [
                row for row in rows
                if (processed_root / "gray_frames" / user / exp / row["filename"]).is_file()
            ]
            if not rows:
                continue
            if max_samples_per_sequence is not None:
                rows = rows[:max_samples_per_sequence]
            if experiment == "exp1":
                available_exp1_users.add(user)
            sequence_root = find_raw_sequence(raw_root, user, exp)
            source_events = load_raw_events(sequence_root)
            roi = fixed_square_roi(rows, sensor_width, sensor_height)
            events_512 = remap_events(source_events, roi, 512)
            events_256 = remap_events(source_events, roi, 256)
            if max_samples_per_sequence is not None:
                last_event_end = max(float(row["event_t_end"]) for row in rows)
                for events in (events_512, events_256):
                    end_index = int(
                        np.searchsorted(events["t"], last_event_end, side="right")
                    )
                    for key in events:
                        events[key] = events[key][:end_index]
            sequence_id = f"{user}/{exp}"
            e2vid_path = role_root / "e2vid_512" / user / exp / "events.txt"
            etnet_path = role_root / "etnet_256" / user / exp / "events.h5"
            if method in ("e2vid", "both"):
                write_e2vid_events(e2vid_path, events_512, 512)
            metadata_path = role_root / "sequence_metadata" / user / f"{exp}.json"
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(
                json.dumps(
                    {
                        "user": user,
                        "experiment": exp,
                        "raw_sequence": str(sequence_root),
                        "raw_event_file": source_events["event_path"],
                        "sequence_roi_xyxy": list(roi),
                        "sensor_resolution_xy": [sensor_width, sensor_height],
                        "source_events": int(len(source_events["t"])),
                        "e2vid_events": int(len(events_512["t"])),
                        "etnet_events": int(len(events_256["t"])),
                        "target_rows": int(len(rows)),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            targets_512: list[np.ndarray] = []
            targets_256: list[np.ndarray] = []
            for row in rows:
                source = processed_root / "gray_frames" / user / exp / row["filename"]
                image = load_gray(source, 512)
                targets_512.append(image)
                targets_256.append(load_gray_array(image, 256))
                target_path = role_root / "targets_512" / user / exp / row["filename"]
                target_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target_path), image)
                target_256_path = role_root / "targets_256" / user / exp / row["filename"]
                target_256_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target_256_path), targets_256[-1])
            if method in ("etnet", "both"):
                write_etnet_h5(etnet_path, events_256, rows, targets_256, 256)
            counts["sequences"] += 1
            for index, row in enumerate(rows):
                if index % sample_stride != 0:
                    continue
                event_start_512, event_end_512 = interval_indices(events_512, row)
                event_start_256, event_end_256 = interval_indices(events_256, row)
                all_manifest_rows.append({
                    "split": split,
                    "role": role,
                    "user": user,
                    "experiment": exp,
                    "sequence_id": sequence_id,
                    "frame_index": row["frame_index"],
                    "filename": row["filename"],
                    "rgb_timestamp_cpu": row["rgb_timestamp_cpu"],
                    "event_t_start": row["event_t_start"],
                    "event_t_end": row["event_t_end"],
                    "event_start_index": str(event_start_512),
                    "event_end_index": str(event_end_512),
                    "event_start_index_256": str(event_start_256),
                    "event_end_index_256": str(event_end_256),
                    "e2vid_events": str(e2vid_path.relative_to(role_root)) if method in ("e2vid", "both") else "",
                    "etnet_events": str(etnet_path.relative_to(role_root)) if method in ("etnet", "both") else "",
                    "target_512": str((Path("targets_512") / user / exp / row["filename"]).as_posix()),
                    "target_256": str((Path("targets_256") / user / exp / row["filename"]).as_posix()),
                    "sequence_roi_x1": str(roi[0]),
                    "sequence_roi_y1": str(roi[1]),
                    "sequence_roi_x2": str(roi[2]),
                    "sequence_roi_y2": str(roi[3]),
                })
                counts[split] += 1
    missing_exp1 = users - available_exp1_users
    if missing_exp1:
        all_manifest_rows = [row for row in all_manifest_rows if row["user"] not in missing_exp1]
        for split in ("train", "val", "test"):
            counts[split] = sum(row["split"] == split for row in all_manifest_rows)
    fields = list(all_manifest_rows[0].keys()) if all_manifest_rows else []
    if not fields:
        raise ValueError(f"No valid rows were exported for {role}")
    with (role_root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_manifest_rows)
    for split in ("train", "val", "test"):
        with (role_root / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for row in all_manifest_rows if row["split"] == split)
    write_protocol_file(
        role_root,
        protocol,
        role,
        users - missing_exp1,
        missing_exp1,
        method,
        max_samples_per_sequence,
    )
    counts["users"] = len(users - missing_exp1)
    counts["users_without_exp1"] = len(missing_exp1)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare reduced RGBE-Gaze data for E2VID and ET-Net training")
    parser.add_argument("--processed-root", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--protocol", choices=("reduced", "full"), default="reduced")
    parser.add_argument("--generic-users", default="1-50")
    parser.add_argument("--specific-users", default="51-66")
    parser.add_argument("--sensor-width", type=int, default=1280)
    parser.add_argument("--sensor-height", type=int, default=720)
    parser.add_argument("--roles", choices=("generic", "specific", "both"), default="both")
    parser.add_argument("--method", choices=("e2vid", "etnet", "both"), default="both")
    parser.add_argument(
        "--max-samples-per-sequence",
        type=int,
        default=None,
        help="Optional smoke-test limit; keep only the first N target rows per user/experiment",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_samples_per_sequence is not None and args.max_samples_per_sequence < 1:
        parser.error("--max-samples-per-sequence must be positive")

    jobs = []
    if args.roles in ("generic", "both"):
        jobs.append(("generic", parse_users(args.generic_users)))
    if args.roles in ("specific", "both"):
        jobs.append(("specific", parse_users(args.specific_users)))
    summary = {"protocol": args.protocol, "method": args.method, "roles": {}}
    for role, users in jobs:
        counts = export_role(
            args.processed_root, args.raw_root, args.output_root, users, role,
            args.protocol,
            args.method,
            args.sensor_width,
            args.sensor_height,
            args.overwrite,
            args.max_samples_per_sequence,
        )
        summary["roles"][role] = counts
        print(f"Prepared {role}: {json.dumps(counts, sort_keys=True)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary: {args.output_root / 'summary.json'}")


if __name__ == "__main__":
    main()

