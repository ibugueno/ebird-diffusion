"""Shared data and checkpoint utilities for the RGBE-Gaze retraining scripts.

The code in this module deliberately lives outside ``third_party``.  The
vendored E2VID and ET-Net sources remain unchanged, while this module adapts
their native event tensors to the RGBE-Gaze manifests produced by
``prepare_rgbe_training_data.py``.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import cv2
import h5py
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("split") == split]
    if not rows:
        raise ValueError(f"No rows for split={split} in {manifest}")
    return rows


def group_rows(rows: Sequence[dict[str, str]]) -> list[list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["sequence_id"]].append(row)
    ordered = []
    for sequence_id in sorted(groups):
        sequence = sorted(
            groups[sequence_id],
            key=lambda row: int(row["event_start_index"]),
        )
        ordered.append(sequence)
    return ordered


class TextEventStream:
    """Memory-mapped-ish reader for an E2VID text event stream.

    Streams are small enough for the RGBE-Gaze face crop to fit in memory and
    loading them once per sequence avoids repeatedly parsing text during an
    epoch.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        with path.open("r", encoding="utf-8") as stream:
            first = stream.readline().strip().split()
            if len(first) != 2:
                raise ValueError(f"Invalid E2VID header in {path}")
            self.width, self.height = int(first[0]), int(first[1])
            values = np.loadtxt(stream, dtype=np.float64)
        if values.size == 0:
            values = np.empty((0, 4), dtype=np.float64)
        values = np.atleast_2d(values)
        if values.shape[1] != 4:
            raise ValueError(f"Expected t x y polarity columns in {path}")
        self.events = values

    def window(self, start: int, end: int) -> np.ndarray:
        return self.events[int(start) : int(end)].copy()


class H5EventStream:
    """Reader for the native ET-Net HDF5 event export."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with h5py.File(path, "r") as handle:
            resolution = np.asarray(handle.attrs["sensor_resolution"]).astype(int)
            self.width, self.height = int(resolution[0]), int(resolution[1])
            self.x = np.asarray(handle["events/xs"], dtype=np.float32)
            self.y = np.asarray(handle["events/ys"], dtype=np.float32)
            self.t = np.asarray(handle["events/ts"], dtype=np.float64)
            # The HDF5 format stores polarity as 0/1; ET-Net converts it to
            # -1/+1 before voxelization.
            self.p = np.asarray(handle["events/ps"], dtype=np.float32) * 2.0 - 1.0

    def window(self, start: int, end: int) -> np.ndarray:
        start, end = int(start), int(end)
        return np.column_stack((self.t[start:end], self.x[start:end], self.y[start:end], self.p[start:end]))


def event_to_voxel(events: np.ndarray, num_bins: int, width: int, height: int) -> torch.Tensor:
    """Build the bilinearly-interpolated signed voxel grid used by E2VID.

    The returned tensor has shape ``(num_bins, height, width)``.  Timestamps
    are normalized independently inside each event window, exactly as in the
    official E2VID voxel-grid utility.
    """

    grid = np.zeros((int(num_bins), int(height), int(width)), dtype=np.float32)
    if events.size == 0:
        return torch.from_numpy(grid)
    timestamps = events[:, 0].astype(np.float32)
    xs = events[:, 1].astype(np.int64)
    ys = events[:, 2].astype(np.int64)
    polarity = events[:, 3].astype(np.float32)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    timestamps, xs, ys, polarity = timestamps[valid], xs[valid], ys[valid], polarity[valid]
    if timestamps.size == 0:
        return torch.from_numpy(grid)
    delta = float(timestamps[-1] - timestamps[0])
    if delta <= 0:
        normalized = np.zeros_like(timestamps)
    else:
        normalized = (num_bins - 1) * (timestamps - timestamps[0]) / delta
    lower = np.floor(normalized).astype(np.int64)
    upper = lower + 1
    weight_upper = normalized - lower
    weight_lower = 1.0 - weight_upper
    flat = grid.reshape(num_bins, -1)
    locations = xs + ys * width
    keep = (lower >= 0) & (lower < num_bins)
    np.add.at(flat, (lower[keep], locations[keep]), polarity[keep] * weight_lower[keep])
    keep = (upper >= 0) & (upper < num_bins)
    np.add.at(flat, (upper[keep], locations[keep]), polarity[keep] * weight_upper[keep])
    return torch.from_numpy(grid)


def load_target(path: Path, resolution: int) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read target image: {path}")
    if image.shape[:2] != (resolution, resolution):
        image = cv2.resize(image, (resolution, resolution), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image.copy()).float().div(255.0).unsqueeze(0)


def normalize_e2vid_voxel(voxel: torch.Tensor) -> torch.Tensor:
    nonzero = voxel != 0
    count = int(nonzero.sum())
    if count == 0:
        return voxel
    values = voxel[nonzero]
    mean = values.mean()
    std = values.std(unbiased=False).clamp_min(1e-6)
    return torch.where(nonzero, (voxel - mean) / std, torch.zeros_like(voxel))


def detach_state(state):
    if state is None:
        return None
    if isinstance(state, (tuple, list)):
        return type(state)(detach_state(value) for value in state)
    if isinstance(state, dict):
        return {key: detach_state(value) for key, value in state.items()}
    if torch.is_tensor(state):
        return state.detach()
    return state


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(path: Path, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, best_val: float, config: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "best_val": float(best_val),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": dict(config),
        },
        path,
    )


def find_default_manifest(data_root: Path, role: str) -> Path:
    path = data_root / role / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run prepare_rgbe_training_data.py first."
        )
    return path

