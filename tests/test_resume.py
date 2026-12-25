import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from vessels.inference import predict
from vessels.models import build
from vessels.train import config, train


class Resume(unittest.TestCase):
    def test_feature_cache(self):
        x = np.eye(48, dtype="float32")
        mask = x == 0
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "val.npy"
            args = build("mlp"), "mlp", x, mask, ([0] * 10, [1] * 10), config(True)
            a = predict(*args, file)
            with patch("vessels.inference.maps", side_effect=AssertionError):
                np.testing.assert_equal(a, predict(*args, file))
            self.assertTrue((a[~mask] == 0).all())

    def test_resume_and_reject_mismatch(self):
        torch.set_num_threads(2)
        cfg = config(True)
        cfg.update(patch=32, stride=24, epochs=2)
        sets = {k: [(Path(k + ".png"),)] for k in ("train", "val", "test")}

        def image(pair):
            self.assertNotEqual(pair[0].stem, "test")
            x = np.eye(32, dtype="float32")
            return x, x > 0, np.ones_like(x, bool)

        with TemporaryDirectory() as tmp, patch("vessels.data.read", side_effect=image):
            from vessels import train as module

            original = module.batches

            def interrupted(*args):
                if (Path(tmp) / "smoke/fcn/latest.pt").exists():
                    raise InterruptedError()
                yield from original(*args)

            with (
                patch("vessels.train.batches", side_effect=interrupted),
                self.assertRaises(InterruptedError),
            ):
                train("fcn", sets, cfg, tmp)
            history = train("fcn", sets, cfg, tmp)
            self.assertEqual(len(history), 2)
            self.assertEqual(history, train("fcn", sets, cfg, tmp))
            with self.assertRaises(ValueError):
                train("fcn", sets, {**cfg, "seed": 123}, tmp)
