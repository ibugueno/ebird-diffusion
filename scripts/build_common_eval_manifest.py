#!/usr/bin/env python3
"""Build a deterministic evaluation manifest shared by two protocols."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def sample_key(row: dict[str, str]) -> tuple[str, str, str]:
    return row["user"], row["experiment"], row["filename"]


def row_sort_key(row: dict[str, str]) -> tuple[int, int, int, str]:
    user_digits = "".join(character for character in row["user"] if character.isdigit())
    experiment_digits = "".join(
        character for character in row["experiment"] if character.isdigit()
    )
    return (
        int(user_digits or 0),
        int(experiment_digits or 0),
        int(float(row.get("frame_index", 0))),
        row["filename"],
    )


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    required = {"user", "experiment", "filename"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return rows


def balanced_rows(rows: list[dict[str, str]], samples_per_user: int) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["user"]].append(row)
    users = sorted(grouped, key=lambda value: int("".join(c for c in value if c.isdigit()) or 0))
    selected: list[dict[str, str]] = []
    for offset in range(samples_per_user):
        selected.extend(
            grouped[user][offset]
            for user in users
            if offset < len(grouped[user])
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a fixed paired evaluation manifest from two protocols"
    )
    parser.add_argument("--manifest-a", required=True, type=Path)
    parser.add_argument("--manifest-b", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples-per-user", type=int)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.samples_per_user is not None and args.samples_per_user < 1:
        parser.error("--samples-per-user must be positive")
    if args.limit == 0 or args.limit < -1:
        parser.error("--limit must be -1 or a positive integer")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}; pass --overwrite")

    rows_a = read_manifest(args.manifest_a)
    rows_b = read_manifest(args.manifest_b)
    rows_b_by_key = {sample_key(row): row for row in rows_b}
    common = [row for row in rows_a if sample_key(row) in rows_b_by_key]
    common.sort(key=row_sort_key)
    if not common:
        raise ValueError("The two manifests have no common samples")

    if args.samples_per_user is not None:
        common = balanced_rows(common, args.samples_per_user)
    if args.limit > 0:
        common = common[: args.limit]
    if not common:
        raise ValueError("The requested sampling limits selected no samples")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_a[0]))
        writer.writeheader()
        writer.writerows(common)

    metadata = {
        "manifest_a": str(args.manifest_a),
        "manifest_b": str(args.manifest_b),
        "common_samples_before_sampling": len(
            [row for row in rows_a if sample_key(row) in rows_b_by_key]
        ),
        "samples_per_user": args.samples_per_user,
        "limit": args.limit,
        "selected_samples": len(common),
        "key": ["user", "experiment", "filename"],
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Wrote common manifest: {args.output}")


if __name__ == "__main__":
    main()
