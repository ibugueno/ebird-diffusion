#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ebird.stunet.data import TemporalRGBEGazeDataset, build_temporal_manifests
from ebird.stunet.model import st_conditional_from_config, stunet_from_config


class STUNetPipelineTest(unittest.TestCase):
    def test_temporal_manifest_and_forward(self):
        with tempfile.TemporaryDirectory(prefix="stunet-test-") as temporary:
            root = Path(temporary) / "dataset"
            for branch in ("gray_frames", "event_accumulate_frames"):
                for experiment in ("exp1", "exp5", "exp6"):
                    directory = root / branch / "user_1" / experiment
                    directory.mkdir(parents=True)
                    for frame in range(12):
                        filename = f"user_1_{experiment}_frame_{frame:06d}_sample.png"
                        Image.fromarray(np.full((16, 16), frame, dtype=np.uint8)).save(directory / filename)

            manifest_dir = Path(temporary) / "manifests"
            counts = build_temporal_manifests(
                root,
                manifest_dir,
                temporal_length=4,
                include_users=["user_1"],
                train_experiments=["exp1"],
                val_experiments=["exp5"],
                test_experiments=["exp6"],
                train_stride=2,
                val_stride=2,
                test_stride=1,
            )
            self.assertEqual(counts["train"], 5)
            self.assertEqual(counts["val"], 5)
            self.assertEqual(counts["test"], 9)

            dataset = TemporalRGBEGazeDataset(
                manifest_dir / "train.csv",
                root,
                resolution=8,
                temporal_length=4,
            )
            self.assertEqual(tuple(dataset[0]["condition"].shape), (4, 1, 8, 8))

            config = {
                "image_size": 8,
                "temporal_length": 4,
                "channels": [4, 8],
                "temporal_downsample": [2],
                "attention_resolutions": [],
                "time_embedding_dim": 16,
                "num_heads": 1,
                "gradient_checkpointing": False,
            }
            base = stunet_from_config(config)
            noisy = torch.randn(2, 1, 8, 8)
            condition = torch.randn(2, 4, 1, 8, 8)
            timesteps = torch.zeros(2, dtype=torch.long)
            self.assertEqual(tuple(base(noisy, timesteps, condition).shape), (2, 1, 8, 8))
            conditional = st_conditional_from_config(base, config)
            self.assertEqual(tuple(conditional(noisy, condition, timesteps).shape), (2, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
