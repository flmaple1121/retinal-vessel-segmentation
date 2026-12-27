import unittest

import numpy as np

from vessels.inference import blend, positions
from vessels.stride import SCHEDULE, WEIGHTS


class StrideAblation(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(SCHEDULE, ((512, 384), (256,)))
        self.assertEqual(
            set(WEIGHTS), {"green-fcn", "green-unet", "rgb-fcn", "rgb-unet"}
        )

    def test_native_coverage_and_probability_averaging(self):
        for stride, count in [(512, 16), (384, 25), (256, 49)]:
            starts = positions(2048, 512, stride)
            self.assertEqual(len(starts) ** 2, count)
            self.assertEqual(starts, list(range(0, 1537, stride)))
            image = np.broadcast_to(np.arange(2048, dtype="float32"), (2048, 2048))
            result = blend(image, 512, stride, lambda tile: tile[0, 0] / 2048)
            expected = [
                np.mean([s for s in starts if s <= x < s + 512]) / 2048
                for x in range(2048)
            ]
            np.testing.assert_allclose(result, np.broadcast_to(expected, image.shape))
