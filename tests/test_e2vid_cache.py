#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from event_reconstruction_baselines.retraining.cache_e2vid import cache_event_stream
from event_reconstruction_baselines.retraining.common import TargetImageCache, TextEventStream


class E2VIDCacheTest(unittest.TestCase):
    def test_npz_cache_matches_text_stream(self):
        with tempfile.TemporaryDirectory(prefix="e2vid-cache-") as temporary:
            text_path = Path(temporary) / "events.txt"
            text_path.write_text(
                "512 512\n"
                "0.100000000 4 5 1\n"
                "0.200000000 8 9 -1\n"
                "0.300000000 10 12 1\n",
                encoding="utf-8",
            )
            record = cache_event_stream(text_path)
            self.assertEqual(record["status"], "created")
            text_stream = TextEventStream(text_path)
            npz_stream = TextEventStream(text_path, prefer_npz=True)
            self.assertEqual((text_stream.width, text_stream.height), (512, 512))
            self.assertEqual(npz_stream.path, text_path.with_suffix(".npz"))
            np.testing.assert_array_equal(text_stream.events, npz_stream.events)

    def test_target_cache_is_bounded(self):
        with tempfile.TemporaryDirectory(prefix="e2vid-target-cache-") as temporary:
            import cv2

            root = Path(temporary)
            for index in range(2):
                cv2.imwrite(str(root / f"target_{index}.png"), np.full((4, 4), index, dtype=np.uint8))
            cache = TargetImageCache(1)
            first = cache.get(root / "target_0.png", 4)
            cache.get(root / "target_1.png", 4)
            cache.get(root / "target_0.png", 4)
            self.assertEqual(tuple(first.shape), (4, 4))
            self.assertEqual(cache.hits, 0)
            self.assertEqual(cache.misses, 3)
            self.assertEqual(len(cache._items), 1)


if __name__ == "__main__":
    unittest.main()
