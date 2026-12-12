#!/usr/bin/env python3
"""Fine-tune the official E2VID recurrent model on RGBE-Gaze.

The trainer uses continuous per-sequence streams and keeps the recurrent state
between selected target frames.  State tensors are detached after every step
to implement truncated BPTT; state is reset at every user/experiment boundary.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    TextEventStream,
    detach_state,
    event_to_voxel,
    find_default_manifest,
    group_rows,
    load_target,
    normalize_e2vid_voxel,
    read_rows,
    save_checkpoint,
    set_seed,
    TargetImageCache,
)


ROOT = Path(__file__).resolve().parents[1]
E2VID_ROOT = ROOT / "third_party" / "e2vid"
if str(E2VID_ROOT) not in sys.path:
    sys.path.insert(0, str(E2VID_ROOT))


def build_model(args: argparse.Namespace, checkpoint: Path | None, device: torch.device) -> torch.nn.Module:
    from model import model as e2vid_arch
    from model.model import E2VIDRecurrent

    if checkpoint is not None:
        raw = torch.load(checkpoint, map_location="cpu")
        if "arch" in raw and "state_dict" in raw:
            # Official E2VID checkpoints carry the architecture name and
            # constructor dictionary used by the original loader.
            architecture = raw["arch"]
            model_type = raw.get("model", raw.get("config", {}).get("model"))
            model_class = getattr(e2vid_arch, architecture, None)
            if model_class is None:
                raise ValueError(f"Unknown E2VID checkpoint architecture: {architecture!r}")
            model = model_class(model_type)
            model.load_state_dict(raw["state_dict"])
        else:
            model = E2VIDRecurrent(
                {
                    "num_bins": args.num_bins,
                    "num_encoders": args.num_encoders,
                    "base_num_channels": args.base_num_channels,
                    "num_residual_blocks": args.num_residual_blocks,
                    "skip_type": args.skip_type,
                    "norm": args.norm,
                    "use_upsample_conv": True,
                    "recurrent_block_type": args.recurrent_block_type,
                }
            )
            model.load_state_dict(raw.get("state_dict", raw), strict=True)
    else:
        model = E2VIDRecurrent(
            {
                "num_bins": args.num_bins,
                "num_encoders": args.num_encoders,
                "base_num_channels": args.base_num_channels,
                "num_residual_blocks": args.num_residual_blocks,
                "skip_type": args.skip_type,
                "norm": args.norm,
                "use_upsample_conv": True,
                "recurrent_block_type": args.recurrent_block_type,
            }
        )
    return model.to(device)


def run_epoch(model: torch.nn.Module, rows: list[dict[str, str]], role_root: Path,
              device: torch.device, resolution: int, num_bins: int,
              optimizer: torch.optim.Optimizer | None, accumulation_steps: int,
              *, prefer_npz_cache: bool = False,
              target_cache: TargetImageCache | None = None) -> float:
    model.train(optimizer is not None)
    total, count, pending = 0.0, 0, 0
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for sequence in group_rows(rows):
        stream = TextEventStream(
            role_root / sequence[0]["e2vid_events"],
            prefer_npz=prefer_npz_cache,
        )
        states = None
        for row in sequence:
            events = stream.window(int(row["event_start_index"]), int(row["event_end_index"]))
            voxel = normalize_e2vid_voxel(
                event_to_voxel(events, num_bins, stream.width, stream.height)
            ).unsqueeze(0).to(device)
            target_path = role_root / row["target_512"]
            if target_cache is None:
                target = load_target(target_path, resolution).unsqueeze(0).to(device)
            else:
                target = (
                    target_cache.get(target_path, resolution)
                    .unsqueeze(0)
                    .float()
                    .div_(255.0)
                    .unsqueeze(0)
                    .to(device, non_blocking=True)
                )
            if optimizer is None:
                with torch.no_grad():
                    prediction, states = model(voxel, states)
                    loss = F.l1_loss(prediction, target)
            else:
                prediction, states = model(voxel, states)
                loss = F.l1_loss(prediction, target)
                (loss / accumulation_steps).backward()
                pending += 1
                if pending >= accumulation_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
            states = detach_state(states)
            total += float(loss.detach().cpu())
            count += 1
    if optimizer is not None and pending:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune E2VID on RGBE-Gaze")
    parser.add_argument("--data-root", type=Path, required=True, help="Root produced by prepare_rgbe_training_data.py")
    parser.add_argument("--role", choices=("generic", "specific"), default="generic")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Official or trainer checkpoint for initialization")
    parser.add_argument("--resume", type=Path, default=None, help="Trainer checkpoint including optimizer and epoch")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--num-bins", type=int, default=5)
    parser.add_argument("--num-encoders", type=int, default=4)
    parser.add_argument("--base-num-channels", type=int, default=32)
    parser.add_argument("--num-residual-blocks", type=int, default=2)
    parser.add_argument("--skip-type", choices=("sum", "concat"), default="sum")
    parser.add_argument("--recurrent-block-type", choices=("convlstm", "convgru"), default="convlstm")
    parser.add_argument("--norm", default=None)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument(
        "--use-npz-cache",
        action="store_true",
        help="Prefer adjacent events.npz caches created by cache_e2vid.py",
    )
    parser.add_argument(
        "--target-cache-size",
        type=int,
        default=0,
        help="Number of decoded target images to keep in RAM; 0 disables it",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.accumulation_steps < 1 or args.target_cache_size < 0:
        raise ValueError("epochs and accumulation-steps must be positive; target-cache-size cannot be negative")
    set_seed(args.seed)
    if args.device.lower() == "cpu":
        device = torch.device("cpu")
    elif args.device.startswith("cuda"):
        device = torch.device(args.device)
    else:
        device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    role_root = args.data_root / args.role
    manifest = args.manifest or find_default_manifest(args.data_root, args.role)
    train_rows = read_rows(manifest, "train")
    val_rows = read_rows(manifest, "val")
    target_cache = (
        TargetImageCache(args.target_cache_size)
        if args.target_cache_size > 0
        else None
    )
    initialization = args.resume or args.checkpoint
    model = build_model(args, initialization, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    start_epoch, best_val = 1, float("inf")
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state.get("best_val", best_val))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "epoch_metrics.csv"
    if not metrics_path.exists() or start_epoch == 1:
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["epoch", "train_loss", "val_loss", "is_best", "snapshot"])
    print(
        f"E2VID role={args.role} device={device} train={len(train_rows)} "
        f"val={len(val_rows)} npz_cache={args.use_npz_cache} "
        f"target_cache={args.target_cache_size}"
    )
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(
            model, train_rows, role_root, device, args.resolution, args.num_bins,
            optimizer, args.accumulation_steps,
            prefer_npz_cache=args.use_npz_cache,
            target_cache=target_cache,
        )
        val_loss = run_epoch(
            model, val_rows, role_root, device, args.resolution, args.num_bins,
            None, args.accumulation_steps,
            prefer_npz_cache=args.use_npz_cache,
            target_cache=target_cache,
        )
        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
        snapshot = ""
        if is_best or epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            snapshot_path = args.output_dir / "checkpoints" / f"epoch_{epoch:04d}.pt"
            save_checkpoint(snapshot_path, model=model, optimizer=optimizer, epoch=epoch, best_val=best_val, config=vars(args))
            snapshot = str(snapshot_path)
            if is_best:
                save_checkpoint(args.output_dir / "checkpoints" / "best.pt", model=model, optimizer=optimizer, epoch=epoch, best_val=best_val, config=vars(args))
        save_checkpoint(args.output_dir / "checkpoints" / "last.pt", model=model, optimizer=optimizer, epoch=epoch, best_val=best_val, config=vars(args))
        with metrics_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([epoch, f"{train_loss:.10f}", f"{val_loss:.10f}", int(is_best), snapshot])
        print(f"Epoch {epoch}/{args.epochs} | train={train_loss:.6f} | val={val_loss:.6f}")
    if target_cache is not None:
        print(f"Target cache: {target_cache.summary()}")


if __name__ == "__main__":
    main()

