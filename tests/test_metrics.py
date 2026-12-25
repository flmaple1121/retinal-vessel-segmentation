import unittest

import numpy as np

from vessels.metrics import average_precision, choose, scores, sweep


class Metrics(unittest.TestCase):
    def test_geometry(self):
        y = np.eye(20, dtype=bool)
        m = np.ones_like(y)
        self.assertTrue(
            all(v == 1 for v in scores(y.astype(float), y, m, 0.5).values())
        )
        p = y.astype(float)
        p[10, 10] = 0
        self.assertLess(scores(p, y, m, 0.5)["cldice"], 1)
        self.assertEqual(scores(np.roll(y, 1, 1).astype(float), y, m, 0.5)["dice"], 0)
        empty = scores(np.zeros_like(p), y, m, 0.5)
        self.assertTrue(np.isnan(empty["precision"]))
        self.assertEqual(empty["recall"], 0)
        m[10, 10] = False
        self.assertEqual(scores(p, y, m, 0.5)["dice"], 1)

    def test_tied_ap_and_threshold(self):
        p = np.array([0.7, 0.7, 0.1, 0.2])
        y = np.array([1, 0, 0, 0], bool)
        self.assertEqual(average_precision(p, y), 0.5)
        grid = np.array([0.1, 0.5, 0.7])
        curve = sweep(p, y, np.ones_like(y), grid)
        np.testing.assert_allclose(curve, [0.4, 2 / 3, 2 / 3])
        self.assertEqual(choose([curve], grid)[0], 0.5)
