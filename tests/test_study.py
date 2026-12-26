import unittest

import numpy as np
import pandas as pd
import torch

from vessels.analysis import interval, paired_effects, width_curve
from vessels.models import SKIPS, build
from vessels.study import job_id, jobs, match_precision, measurements, variants
from vessels.study_data import diameter, widths


class StudyTests(unittest.TestCase):
    def test_matrix(self):
        torch.set_num_threads(2)
        self.assertEqual(len(set(map(job_id, jobs(False)))), 24)
        self.assertEqual(len(jobs(True)), 1)
        for name, levels in SKIPS.items():
            for rgb in (False, True):
                net = build(name, 4, rgb)
                x = torch.randn(2, 3 if rgb else 1, 32, 32)
                out = net(x)
                self.assertEqual(out.shape, (2, 1, 32, 32))
                out.mean().backward()
                for i, layer in enumerate(reversed(net.decode)):
                    self.assertEqual(
                        layer[0].in_channels, 4 * 2**i * (1 + (i in levels))
                    )
                    self.assertIsNotNone(layer[0].weight.grad)

    def test_calibration(self):
        rows = [
            {
                "threshold": 0.5,
                "precision": p,
                "grid": [0.3, 0.5, 0.7],
                "dice_curve": [0.2, 0.9, 0.4],
            }
            for p in ([0.6, 0.7, 0.8], [0.8, 0.9, None])
        ]
        a, b = match_precision(rows)
        self.assertAlmostEqual(a["target"], 0.8)
        self.assertEqual((a["matched"], b["matched"]), (0.7, 0.3))
        rows[0]["precision"] = [0.1, 0.2, None]
        with self.assertRaises(ValueError):
            match_precision(rows)

    def test_original_grid_and_fusion(self):
        x = np.random.default_rng(42).random((20, 40), dtype=np.float32)
        field = np.ones_like(x, bool)
        seen = []

        def infer(a):
            seen.append(a.shape)
            return a

        results = dict(
            variants(x, field, "hrf", {"diameter": diameter(field) / 2}, infer)
        )
        self.assertEqual(seen, [(20, 40), (10, 20)])
        np.testing.assert_allclose(results["fusion"], (x + results["normalized"]) / 2)
        degraded = dict(variants(x, field, "fives", {}, infer))
        self.assertEqual(list(degraded), ["native", "1024", "512"])
        self.assertTrue(all(v.shape == x.shape for v in degraded.values()))

    def test_widths(self):
        field = np.ones((32, 32), bool)
        y = np.zeros_like(field)
        y[5, 3:20] = True
        center, w = widths(y, field)
        np.testing.assert_allclose(w, 2 / diameter(field))
        g = np.searchsorted([w[0], w[0] * 2], w)
        row = measurements(y.astype(float), y, field, center, g, g, 0.5)
        self.assertEqual(row["thin"], 1)
        self.assertTrue(np.isnan(row["medium"]))
        curve = width_curve(pd.DataFrame([row]), range(30))
        self.assertEqual(curve.iloc[0].recall, 1)
        self.assertEqual(curve.iloc[0].pixels, 17)

    def test_paired_contrast(self):
        rows = [
            {
                "dataset": "fives",
                "strategy": "native",
                "protocol": "dice",
                "input": "green",
                "image": img,
                "seed": 42,
                "method": m,
                "thin": v,
            }
            for img in ["32_A.png", "48_A.png", "100_D.png"]
            for m, v in zip(SKIPS, [0.2, 0.4, 0.5, 0.7], strict=True)
        ]
        effects = paired_effects(pd.DataFrame(rows))
        result = interval(effects.set_index("image").fine_effect, 100)
        self.assertEqual(result["photos"], 2)
        self.assertAlmostEqual(result["mean_pp"], 20)
        self.assertAlmostEqual(result["low_pp"], 20)
