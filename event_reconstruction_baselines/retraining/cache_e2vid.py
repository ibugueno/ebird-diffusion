#!/usr/bin/env python3
"""Create compressed binary caches for the exported E2VID event streams.

The RGBE-Gaze exporter keeps the native ``events.txt`` files for portability.
This script creates an adjacent ``events.npz`` cache without deleting or
modifying the text source.  The trainer can use the cache with
``--use-npz-cache``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_text_events(path: Path) -> tuple[int, int, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        header = stream.readline().strip().split()
        if len(header) != 2:
            raise ValueError(f"Invalid E2VID header in {path}")
        width, height = int(header[0]), int(header[1])
        values = np.loadtxt(stream, dtype=np.float64)
    if values.size == 0:
        values = np.empty((0, 4), dtype=np.float64)
    values = np.atleast_2d(values)
    if values.shape[1] != 4:
        raise ValueError(f"Expected t x y polarity columns in {path}")
    return width, height, values


def cache_event_stream(text_path: Path, *, overwrite: bool = False) -> dict[str, object]:
    """Convert one text stream and return size/event statistics."""

    text_path = Path(text_path)
    if text_path.suffix != ".txt":
        raise ValueError(f"Expected an events.txt path, received {text_path}")
    if not text_path.is_file():
        raise FileNotFoundError(text_path)
    cache_path = text_path.with_suffix(".npz")
    if cache_path.exists() and not overwrite:
        with np.load(cache_path, allow_pickle=False) as archive:
            events = int(len(archive["t"]))
            width = int(np.asarray(archive["width"]).item())
            height = int(np.asarray(archive["height"]).item())
        return {
            "text": str(text_path),
            "cache": str(cache_path),
            "events": events,
            "width": width,
            "height": height,
            "text_bytes": text_path.stat().st_size,
            "cache_bytes": cache_path.stat().st_size,
            "status": "existing",
        }

    width, height, values = read_text_events(text_path)
    np.savez_compressed(
        cache_path,
        t=values[:, 0].astype(np.float64, copy=False),
        x=values[:, 1].astype(np.int16, copy=False),
        y=values[:, 2].astype(np.int16, copy=False),
        p=values[:, 3].astype(np.int8, copy=False),
        width=np.asarray(width, dtype=np.int32),
        height=np.asarray(height, dtype=np.int32),
    )
    return {
        "text": str(text_path),
        "cache": str(cache_path),
        "events": int(len(values)),
        "width": width,
        "height": height,
        "text_bytes": text_path.stat().st_size,
        "cache_bytes": cache_path.stat().st_size,
        "status": "created",
    }


def manifest_streams(data_root: Path, role: str) -> list[Path]:
    role_root = data_root / role
    manifest_path = role_root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}; run prepare_rgbe_training_data.py first"
        )
    paths: set[Path] = set()
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            relative = (row.get("e2vid_events") or "").strip()
            if relative:
                paths.add(role_root / relative)
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=("generic", "specific"),
        default=("generic", "specific"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="Optional JSON path for the conversion summary",
    )
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    for role in args.roles:
        paths = manifest_streams(args.data_root, role)
        print(f"Role={role} streams={len(paths)}")
        for index, path in enumerate(paths, start=1):
            record = cache_event_stream(path, overwrite=args.overwrite)
            record["role"] = role
            records.append(record)
            if index == 1 or index == len(paths) or index % 10 == 0:
                print(
                    f"  [{index}/{len(paths)}] {path} "
                    f"({record['text_bytes']} -> {record['cache_bytes']} bytes)"
                )

    text_bytes = sum(int(record["text_bytes"]) for record in records)
    cache_bytes = sum(int(record["cache_bytes"]) for record in records)
    summary = {
        "data_root": str(args.data_root),
        "roles": list(args.roles),
        "streams": len(records),
        "events": sum(int(record["events"]) for record in records),
        "text_bytes": text_bytes,
        "cache_bytes": cache_bytes,
        "compression_ratio": (cache_bytes / text_bytes) if text_bytes else None,
        "records": records,
    }
    summary_path = args.summary_path or (args.data_root / "e2vid_cache_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Created/reused {len(records)} caches; "
        f"total size {text_bytes} -> {cache_bytes} bytes"
    )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
