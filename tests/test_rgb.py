import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from vessels import data, rgb
from vessels.inference import predict
from vessels.models import build
from vessels.train import batches, config, normalization


class RGB(unittest.TestCase):
    def test_channels_stats_crops_and_tiles(self):
        torch.set_num_threads(2)
        cfg = dict(config(True), rgb=True, patch=32, stride=24, patches_per_image=3)
        with TemporaryDirectory() as tmp:
            pair = Path(tmp) / "image.png", Path(tmp) / "label.png"
            x = np.random.default_rng(42).integers(20, 255, (48, 48, 3), dtype=np.uint8)
            x[:3] = 0
            cv2.imwrite(str(pair[0]), x[:, :, ::-1])
            cv2.imwrite(str(pair[1]), (x[..., 0] > 128).astype("uint8") * 255)
            image, _, mask = data.read(pair, rgb=True)
            np.testing.assert_allclose(image, x / 255)
            stats = normalization("rgb", [pair], cfg, tmp)
            pixels = x[3:].reshape(-1, 3) / 255
            np.testing.assert_allclose(
                stats, [pixels.mean(0), pixels.std(0)], atol=1e-6
            )
            batches_seen = list(
                batches("fcn", [pair], cfg, tmp, stats, np.random.default_rng(1))
            )
            self.assertEqual([len(a) for a, _, _ in batches_seen], [2, 1])
            for a, y, m in batches_seen:
                self.assertEqual(a.shape[1:], (3, 32, 32))
                red = a[:, :1] * stats[1][0] + stats[0][0]
                np.testing.assert_equal(red > 128.5 / 255, y)
                np.testing.assert_equal(red > 0.05, m)
            for name in rgb.METHODS:
                model = build(name, 4, rgb=True)
                prob = predict(model, name, image, mask, stats, cfg)
                self.assertEqual(prob.shape, mask.shape)
                self.assertTrue(np.isfinite(prob).all())

    @patch("torch.cuda.device_count", return_value=1)
    def test_full_requires_two_gpus(self, _):
        with self.assertRaisesRegex(RuntimeError, "T4 x2"):
            rgb.parallel(None, None)
