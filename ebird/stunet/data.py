from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FRAME_PATTERN = re.compile(r"(?:^|_)frame_(\d+)(?:_|$)", re.IGNORECASE)
USER_PATTERN = re.compile(r"^user_(\d+)$", re.IGNORECASE)
EXPERIMENT_PATTERN = re.compile(r"^exp(?:eriment)?_?(\d+)$", re.IGNORECASE)


def _normalize_user(value: str) -> str:
    match = re.fullmatch(r"(?:user_?)?(\d+)", str(value).strip().lower())
    return f"user_{int(match.group(1))}" if match else str(value).strip()


def _normalize_experiment(value: str) -> str:
    match = re.fullmatch(r"(?:exp(?:eriment)?_?)?(\d+)", str(value).strip().lower())
    return f"exp{int(match.group(1))}" if match else str(value).strip()


def _numeric_user_key(user: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", user)
    return (int(match.group(1)) if match else 10**9, user)


def _identity(relative: Path) -> tuple[str, str]:
    user = "unknown"
    experiment = "unknown"
    for part in relative.parts[:-1]:
        user_match = USER_PATTERN.match(part)
        experiment_match = EXPERIMENT_PATTERN.match(part)
        if user_match:
            user = f"user_{int(user_match.group(1))}"
        if experiment_match:
            experiment = f"exp{int(experiment_match.group(1))}"
    if user == "unknown" or experiment == "unknown":
        raise ValueError(f"Could not infer user/experiment from path: {relative}")
    return user, experiment


def _frame_index(path: Path, fallback: int) -> int:
    match = FRAME_PATTERN.search(path.name)
    return int(match.group(1)) if match else fallback


def _images(root: Path) -> dict[Path, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    return {
        path.relative_to(root): path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def _contiguous_sequences(
    paths: list[Path], events: dict[Path, Path], targets: dict[Path, Path], temporal_length: int
) -> list[tuple[list[Path], Path]]:
    ordered = sorted(paths, key=lambda path: (_frame_index(path, 0), str(path)))
    sequences: list[tuple[list[Path], Path]] = []
    for end in range(temporal_length - 1, len(ordered)):
        window = ordered[end - temporal_length + 1 : end + 1]
        indices = [_frame_index(path, index) for index, path in enumerate(window)]
        if len(indices) > 1 and any(b != a + 1 for a, b in zip(indices, indices[1:])):
            continue
        sequences.append((window, window[-1]))
    return sequences


def _write(path: Path, rows: list[dict[str, str]], temporal_length: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [f"event_path_{index}" for index in range(temporal_length)] + [
        "target_path",
        "user",
        "experiment",
        "filename",
        "sequence_start_frame",
        "sequence_end_frame",
        "split",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_temporal_manifests(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    temporal_length: int = 10,
    include_users: Iterable[str] | None = None,
    train_experiments: Iterable[str] | None = None,
    val_experiments: Iterable[str] | None = None,
    test_experiments: Iterable[str] | None = None,
    train_stride: int = 1,
    val_stride: int = 1,
    test_stride: int = 1,
    drop_users_without_train: bool = False,
) -> dict[str, int]:
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    if temporal_length < 1:
        raise ValueError("temporal_length must be positive")
    strides = {"train": int(train_stride), "val": int(val_stride), "test": int(test_stride)}
    if any(value < 1 for value in strides.values()):
        raise ValueError("Manifest strides must be at least 1")

    target_images = _images(dataset_root / "gray_frames")
    event_images = _images(dataset_root / "event_accumulate_frames")
    selected_users = {_normalize_user(value) for value in include_users} if include_users else None
    if selected_users:
        target_images = {
            relative: path
            for relative, path in target_images.items()
            if _identity(relative)[0] in selected_users
        }
        event_images = {
            relative: path
            for relative, path in event_images.items()
            if _identity(relative)[0] in selected_users
        }

    common = sorted(set(target_images) & set(event_images))
    missing_events = len(set(target_images) - set(event_images))
    missing_targets = len(set(event_images) - set(target_images))
    grouped: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for relative in common:
        user, experiment = _identity(relative)
        grouped[(user, experiment)].append(relative)

    train_set = {_normalize_experiment(value) for value in (train_experiments or [])}
    val_set = {_normalize_experiment(value) for value in (val_experiments or [])}
    test_set = {_normalize_experiment(value) for value in (test_experiments or [])}
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Train, validation, and test experiments overlap")
    if not train_set and not val_set and not test_set:
        raise ValueError("Explicit experiment sets are required for temporal manifests")

    rows_by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    users_with_train: set[str] = set()
    for (user, experiment), relatives in sorted(grouped.items(), key=lambda item: (_numeric_user_key(item[0][0]), item[0][1])):
        if experiment in test_set:
            split = "test"
        elif experiment in val_set:
            split = "val"
        elif experiment in train_set:
            split = "train"
        else:
            continue
        sequences = _contiguous_sequences(relatives, event_images, target_images, temporal_length)
        for sequence_index, (window, target_relative) in enumerate(sequences):
            if sequence_index % strides[split] != 0:
                continue
            row = {
                **{f"event_path_{index}": str(event_images[path].relative_to(dataset_root)) for index, path in enumerate(window)},
                "target_path": str(target_images[target_relative].relative_to(dataset_root)),
                "user": user,
                "experiment": experiment,
                "filename": target_relative.name,
                "sequence_start_frame": str(_frame_index(window[0], 0)),
                "sequence_end_frame": str(_frame_index(target_relative, 0)),
                "split": split,
            }
            rows_by_split[split].append(row)
            if split == "train":
                users_with_train.add(user)

    requested_users = selected_users or {user for user, _ in grouped}
    users_without_train = requested_users - users_with_train
    if drop_users_without_train and users_without_train:
        for split in rows_by_split:
            rows_by_split[split] = [row for row in rows_by_split[split] if row["user"] in users_with_train]

    rows = [row for split in ("train", "val", "test") for row in rows_by_split[split]]
    if not rows_by_split["train"]:
        raise ValueError("The temporal manifest has no training sequences")
    _write(output_dir / "all.csv", rows, temporal_length)
    for split in ("train", "val", "test"):
        _write(output_dir / f"{split}.csv", rows_by_split[split], temporal_length)
    return {
        "paired_frames": len(common),
        "sequences": sum(len(rows_by_split[split]) for split in rows_by_split),
        "train": len(rows_by_split["train"]),
        "val": len(rows_by_split["val"]),
        "test": len(rows_by_split["test"]),
        "skipped_without_event": missing_events,
        "skipped_without_target": missing_targets,
        "requested_users": len(requested_users),
        "included_users": len(users_with_train),
        "users_without_train": len(users_without_train),
    }


class TemporalRGBEGazeDataset(Dataset):
    """Manifest-backed temporal event windows with one target frame."""

    def __init__(
        self,
        manifest_path: str | Path,
        dataset_root: str | Path,
        *,
        resolution: int,
        temporal_length: int,
        include_condition: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.dataset_root = Path(dataset_root)
        self.resolution = int(resolution)
        self.temporal_length = int(temporal_length)
        self.include_condition = include_condition
        with self.manifest_path.open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError(f"Empty temporal manifest: {self.manifest_path}")
        required = [f"event_path_{index}" for index in range(self.temporal_length)] + ["target_path"]
        missing = [field for field in required if field not in self.rows[0]]
        if missing:
            raise ValueError(f"Temporal manifest is missing columns: {', '.join(missing)}")

    def __len__(self) -> int:
        return len(self.rows)

    def _load(self, relative_path: str) -> torch.Tensor:
        path = self.dataset_root / relative_path
        with Image.open(path) as image:
            image = image.convert("L")
            image = image.resize((self.resolution, self.resolution), Image.Resampling.LANCZOS)
            tensor = TF.to_tensor(image)
        return tensor.mul(2.0).sub(1.0)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        sample: dict[str, object] = {
            "target": self._load(row["target_path"]),
            "filename": row["filename"],
            "user": row["user"],
            "experiment": row["experiment"],
            "sequence_start_frame": row.get("sequence_start_frame", ""),
            "sequence_end_frame": row.get("sequence_end_frame", ""),
        }
        if self.include_condition:
            sample["condition"] = torch.stack(
                [self._load(row[f"event_path_{frame}"]) for frame in range(self.temporal_length)]
            )
        return sample
