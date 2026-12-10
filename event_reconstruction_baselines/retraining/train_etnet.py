#!/usr/bin/env python3
"""Fine-tune the official ET-Net recurrent model on RGBE-Gaze.

This adapter uses ET-Net's native recurrent model and five-bin signed voxel
grid at 256x256.  The RGBE-Gaze exporter keeps one HDF5 event stream per
sequence; this trainer resets ET-Net state at sequence boundaries and detaches
it after every target (truncated BPTT).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    H5EventStream,
    detach_state,
    event_to_voxel,
    find_default_manifest,
    group_rows,
    load_target,
    read_rows,
    save_checkpoint,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[1]
ETNET_ROOT = ROOT / "third_party" / "et-net"
if str(ETNET_ROOT) not in sys.path:
    sys.path.insert(0, str(ETNET_ROOT))


def default_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "num_bins": args.num_bins,
        "base_num_channels": args.base_num_channels,
        "num_encoders": args.num_encoders,
        "num_residual_blocks": args.num_residual_blocks,
        "skip_type": args.skip_type,
        "norm": args.norm,
        "use_upsample_conv": True,
        "recurrent_block_type": args.recurrent_block_type,
        "kernel_size": args.kernel_size,
        "channel_multiplier": args.channel_multiplier,
        "final_activation": "none",
    }


def build_model(args: argparse.Namespace, checkpoint: Path | None, device: torch.device) -> torch.nn.Module:
    from model import model as model_arch

    if checkpoint is None:
        model = model_arch.E2VIDRecurrent(default_kwargs(args))
        return model.to(device)

    raw = torch.load(checkpoint, map_location="cpu")
    if "arch" in raw and "state_dict" in raw and "config" not in raw:
        model = model_arch.E2VIDRecurrent(default_kwargs(args))
        model.load_state_dict(raw["state_dict"], strict=True)
        return model.to(device)

    if "config" in raw and hasattr(raw["config"], "init_obj"):
        model = raw["config"].init_obj("arch", model_arch)
    elif "config" in raw and isinstance(raw["config"], dict):
        arch = raw["config"].get("arch", {})
        name = arch.get("type", "E2VIDRecurrent")
        kwargs = dict(arch.get("args", {}))
        model = getattr(model_arch, name)(kwargs)
    else:
        model = model_arch.E2VIDRecurrent(default_kwargs(args))
    model.load_state_dict(raw.get("state_dict", raw), strict=True)
    return model.to(device)


def prediction_image(model: torch.nn.Module, output: dict[str, torch.Tensor]) -> torch.Tensor:
    image = output["image"]
    # Official ET-Net checkpoints may already include a sigmoid final
    # activation.  For the default no-activation architecture, map the raw
    # image logits to the target range here.
    recurrent = getattr(model, "unetrecurrent", None)
    final_activation = getattr(recurrent, "final_activation", None)
    if final_activation is None:
        image = torch.sigmoid(image)
    return image


def run_epoch(model: torch.nn.Module, rows: list[dict[str, str]], role_root: Path,
              device: torch.device, resolution: int, num_bins: int,
              optimizer: torch.optim.Optimizer | None, accumulation_steps: int) -> float:
    model.train(optimizer is not None)
    total, count, pending = 0.0, 0, 0
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for sequence in group_rows(rows):
        stream = H5EventStream(role_root / sequence[0]["etnet_events"])
        model.reset_states()
        for row in sequence:
            events = stream.window(int(row["event_start_index_256"]), int(row["event_end_index_256"]))
            voxel = event_to_voxel(events, num_bins, stream.width, stream.height).unsqueeze(0).to(device)
            target = load_target(role_root / row["target_256"], resolution).unsqueeze(0).to(device)
            if optimizer is None:
                with torch.no_grad():
                    output = model(voxel)
                    prediction = prediction_image(model, output)
                    loss = F.l1_loss(prediction, target)
            else:
                output = model(voxel)
                prediction = prediction_image(model, output)
                loss = F.l1_loss(prediction, target)
            if optimizer is not None:
                (loss / accumulation_steps).backward()
                pending += 1
                if pending >= accumulation_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
            # ET-Net stores state internally.  Detach it to prevent an entire
            # sequence from remaining in the autograd graph.
            model.states = detach_state(model.states)
            total += float(loss.detach().cpu())
            count += 1
    if optimizer is not None and pending:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ET-Net on RGBE-Gaze")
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
    parser.add_argument("--num-encoders", type=int, default=3)
    parser.add_argument("--base-num-channels", type=int, default=32)
    parser.add_argument("--num-residual-blocks", type=int, default=2)
    parser.add_argument("--skip-type", choices=("sum", "concat"), default="sum")
    parser.add_argument("--recurrent-block-type", choices=("convlstm", "convgru"), default="convlstm")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--channel-multiplier", type=int, default=2)
    parser.add_argument("--norm", default=None)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1 or args.accumulation_steps < 1:
        raise ValueError("epochs and accumulation-steps must be positive")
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
    initialization = args.resume or args.checkpoint
    model = build_model(args, initialization, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, amsgrad=True)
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
    print(f"ET-Net role={args.role} device={device} train={len(train_rows)} val={len(val_rows)}")
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(model, train_rows, role_root, device, args.resolution, args.num_bins, optimizer, args.accumulation_steps)
        val_loss = run_epoch(model, val_rows, role_root, device, args.resolution, args.num_bins, None, args.accumulation_steps)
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


if __name__ == "__main__":
    main()

