#!/usr/bin/env python3
"""Validate generated E2VID/ET-Net RGBE-Gaze training manifests."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import H5EventStream, TextEventStream


def validate_role(root: Path, role: str, method: str) -> dict[str, int]:
    role_root = root / role
    manifest = role_root / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    errors: list[str] = []
    checked_streams: set[str] = set()
    for index, row in enumerate(rows, start=2):
        fields = ["target_512", "target_256"]
        if method in ("e2vid", "both"):
            fields.append("e2vid_events")
        if method in ("etnet", "both"):
            fields.append("etnet_events")
        for field in fields:
            if not (role_root / row[field]).is_file():
                errors.append(f"{role}:{index}: missing {row[field]}")
        start, end = int(row["event_start_index"]), int(row["event_end_index"])
        start_256, end_256 = int(row["event_start_index_256"]), int(row["event_end_index_256"])
        if start < 0 or end < start or start_256 < 0 or end_256 < start_256:
            errors.append(f"{role}:{index}: invalid event interval")
        stream_fields = []
        if method in ("e2vid", "both"):
            stream_fields.append("e2vid_events")
        if method in ("etnet", "both"):
            stream_fields.append("etnet_events")
        for field in stream_fields:
            if row[field] in checked_streams:
                continue
            checked_streams.add(row[field])
            try:
                if field == "e2vid_events":
                    TextEventStream(role_root / row[field])
                else:
                    H5EventStream(role_root / row[field])
            except Exception as exc:  # noqa: BLE001 - report malformed streams together.
                errors.append(f"{role}:{index}: cannot read {row[field]}: {exc}")
        if len(errors) >= 50:
            break
    result = {"rows": len(rows), "streams": len(checked_streams), "errors": len(errors)}
    print(f"{role}: {result}")
    for error in errors[:50]:
        print(f"ERROR: {error}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate E2VID/ET-Net RGBE-Gaze training data")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--roles", choices=("generic", "specific", "both"), default="both")
    parser.add_argument("--method", choices=("e2vid", "etnet", "both"), default="both")
    args = parser.parse_args()
    roles = ("generic", "specific") if args.roles == "both" else (args.roles,)
    results = {role: validate_role(args.data_root, role, args.method) for role in roles}
    if any(result["errors"] for result in results.values()):
        raise SystemExit(1)
    print("Training data validation passed")


if __name__ == "__main__":
    main()

