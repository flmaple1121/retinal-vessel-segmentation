import unittest

import numpy as np

from vessels.inference import blend, positions


class Tiles(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(len(positions(2048, 512, 384)), 5)
        x = np.arange(53 * 71, dtype="float32").reshape(53, 71)
        np.testing.assert_equal(blend(x, 16, 11, lambda a: a), x)
        with self.assertRaises(ValueError):
            positions(128, 16, 32)
