#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FRAME_PATTERN = re.compile(r"(?:^|_)frame_(\d+)(?:_|\.|$)", re.IGNORECASE)


def _user_number(value: str) -> int:
    match = re.search(r"(\d+)$", value)
    if not match:
        raise ValueError(f"Could not parse user identifier: {value}")
    return int(match.group(1))


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _frame_number(path: Path) -> int:
    match = FRAME_PATTERN.search(path.name)
    return int(match.group(1)) if match else 10**12


def _compose_triplet(
    event_path: Path,
    generated_path: Path,
    target_path: Path,
    *,
    gap: int,
    label_height: int,
) -> Image.Image:
    paths = (event_path, generated_path, target_path)
    labels = ("Input (last event frame)", "Reconstruction", "Target")
    images: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    sizes = {image.size for image in images}
    if len(sizes) != 1:
        raise ValueError(
            "Input, reconstruction, and target have different sizes: "
            + ", ".join(f"{path.name}={image.size}" for path, image in zip(paths, images))
        )
    width, height = images[0].size
    canvas = Image.new(
        "RGB",
        (width * 3 + gap * 2, height + label_height),
        "black",
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(max(12, label_height - 12))
    for index, (image, label) in enumerate(zip(images, labels)):
        x = index * (width + gap)
        canvas.paste(image, (x, label_height))
        box = draw.textbbox((0, 0), label, font=font)
        text_width = box[2] - box[0]
        text_height = box[3] - box[1]
        draw.text(
            (x + (width - text_width) / 2, (label_height - text_height) / 2 - box[1]),
            label,
            fill="white",
            font=font,
        )
    return canvas


def _user_directories(root: Path, users: list[str] | None) -> list[Path]:
    requested = None
    if users:
        requested = {_user_number(value) for value in users}
    directories = []
    for path in sorted(root.glob("user_*"), key=lambda value: _user_number(value.name)):
        if not path.is_dir():
            continue
        if requested is not None and _user_number(path.name) not in requested:
            continue
        directories.append(path)
    if not directories:
        raise FileNotFoundError(f"No requested user directories found under {root}")
    return directories


def _create_video(
    sample_dir: Path,
    output_path: Path,
    *,
    fps: int,
    gap: int,
    label_height: int,
    skip_incomplete: bool,
) -> int:
    generated_paths = sorted(sample_dir.glob("generated_*.png"), key=_frame_number)
    if not generated_paths:
        raise FileNotFoundError(f"No generated_*.png files found in {sample_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_path.stem}-") as temporary:
        frame_dir = Path(temporary)
        written = 0
        skipped = 0
        for generated_path in generated_paths:
            suffix = generated_path.name.removeprefix("generated_")
            event_path = sample_dir / f"event_{suffix}"
            target_path = sample_dir / f"target_{suffix}"
            if not event_path.is_file() or not target_path.is_file():
                skipped += 1
                if not skip_incomplete:
                    raise FileNotFoundError(
                        f"Incomplete sample for {generated_path.name}: "
                        f"event={event_path.is_file()}, target={target_path.is_file()}"
                    )
                continue
            frame = _compose_triplet(
                event_path,
                generated_path,
                target_path,
                gap=gap,
                label_height=label_height,
            )
            frame.save(frame_dir / f"frame_{written:06d}.png")
            written += 1
        if written == 0:
            raise ValueError(f"No complete triplets found in {sample_dir}")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frame_dir / "frame_%06d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            check=True,
        )
    if skipped:
        print(f"Skipped {skipped} incomplete samples in {sample_dir}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create per-user Input | Reconstruction | Target MP4 videos from ST-UNet samples"
    )
    parser.add_argument("--samples-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--experiment", default="exp5")
    parser.add_argument("--users", nargs="*", help="Users to include; defaults to all users under samples-dir")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--label-height", type=int, default=44)
    parser.add_argument("--skip-incomplete", action="store_true")
    args = parser.parse_args()
    if args.fps < 1:
        raise ValueError("--fps must be positive")
    if args.gap < 0 or args.label_height < 1:
        raise ValueError("--gap must be non-negative and --label-height must be positive")
    samples_dir = args.samples_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not samples_dir.is_dir():
        raise FileNotFoundError(f"Samples directory does not exist: {samples_dir}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to create MP4 videos")

    created = 0
    for user_dir in _user_directories(samples_dir, args.users):
        sample_dir = user_dir / args.experiment
        if not sample_dir.is_dir():
            print(f"Skipping {user_dir.name}: missing {sample_dir}")
            continue
        output_path = output_dir / f"{user_dir.name}_{args.experiment}.mp4"
        frames = _create_video(
            sample_dir,
            output_path,
            fps=args.fps,
            gap=args.gap,
            label_height=args.label_height,
            skip_incomplete=args.skip_incomplete,
        )
        print(f"Created {output_path} from {frames} frames")
        created += 1
    if created == 0:
        raise ValueError("No videos were created")


if __name__ == "__main__":
    main()
