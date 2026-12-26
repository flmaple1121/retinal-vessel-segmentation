from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from vessels import accelerated, metrics, train


class PipelineTests(TestCase):
    def test_sweep_boundaries(self):
        grid = np.arange(1, 100, dtype=np.float32) / 100
        p = np.r_[0.0, grid, 1.0, grid].astype("float32")
        y = np.arange(len(p)) % 2 == 0
        m = np.arange(len(p)) % 3 != 0
        actual = accelerated.dice_curve(*map(torch.from_numpy, (p, y, m, grid)))
        np.testing.assert_array_equal(actual.numpy(), metrics.sweep(p, y, m, grid))

    def test_cached_data_and_validation(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = []
            rng = np.random.default_rng(42)
            for i in range(3):
                x = rng.integers(30, 256, (80, 80, 3), dtype=np.uint8)
                x[:5] = 0
                pair = (root / f"x{i}.png", root / f"y{i}.png")
                cv2.imwrite(str(pair[0]), x)
                cv2.imwrite(str(pair[1]), (x[:, :, 1] > 120).astype("uint8") * 255)
                pairs.append(pair)
            for rgb in (False, True):
                cfg = dict(
                    train.config(True),
                    rgb=rgb,
                    patch=32,
                    stride=24,
                    patches_per_image=5,
                )
                images, stats = accelerated.load_cache(pairs, rgb, True)
                original = train.normalization("fine", pairs, cfg, root)
                np.testing.assert_allclose(stats, original, atol=1e-12)
                self.assertEqual(images[0][0].dtype, np.uint8)
                self.assertEqual(images[0][0].ndim, 3 if rgb else 2)
                dataset = accelerated.Crops(images, cfg)
                for epoch in [0, 4]:
                    loader = DataLoader(
                        dataset, batch_size=2, sampler=list(dataset.plan(epoch))
                    )
                    expected = train.batches(
                        "fine",
                        pairs,
                        cfg,
                        root,
                        original,
                        np.random.default_rng(cfg["seed"] + epoch),
                    )
                    for batch, ref in zip(loader, expected, strict=True):
                        actual = accelerated.unpack(*batch, *map(torch.tensor, stats))
                        for v, w in zip(actual, ref, strict=True):
                            np.testing.assert_allclose(v.numpy(), w, atol=1e-6)
                model = torch.nn.Conv2d(3 if rgb else 1, 1, 1)
                expected = train.validate(model, "fine", pairs, original, cfg)
                actual = accelerated.validate_cached(model, images, stats, cfg, "cpu")
                self.assertEqual(expected[:2], actual[:2])
                np.testing.assert_allclose(expected[2], actual[2], atol=1e-8)
