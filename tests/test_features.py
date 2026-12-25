import unittest

import numpy as np

from vessels.features import maps, sample


class Features(unittest.TestCase):
    def test_coordinates(self):
        x = np.ones((64, 64), "float32")
        x[:, 31:34] = 0
        m = np.ones_like(x, bool)
        f = maps(x, m)
        self.assertEqual(f.shape, (64, 64, 10))
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_equal(f[:, :, 0], 1 - x)
        self.assertTrue((f[32, 32, 5:] > f[32, 0, 5:]).all())
        y = np.arange(x.size).reshape(x.shape)
        a = sample(f, y, m, 1, np.random.default_rng(42))
        np.testing.assert_allclose(a[a[:, -1].argsort(), :10], f.reshape(-1, 10))
