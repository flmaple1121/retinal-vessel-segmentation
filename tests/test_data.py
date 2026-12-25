import csv
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from vessels.data import DUPLICATES, field, partition, patches, usable


class Data(unittest.TestCase):
    def test_split(self):
        with open("splits/fives.csv") as f:
            rows = list(csv.reader(f))[1:]
        split = dict(rows)
        self.assertEqual(len(split), 800)
        sets = {
            s: [(Path(k),) for k, v in rows if v == s] for s in ("train", "val", "test")
        }
        self.assertEqual([len(x) for x in usable(sets).values()], [479, 119, 200])
        self.assertEqual(split, partition(split, 42))
        for a, b in DUPLICATES:
            self.assertEqual(split[f"train/{a}_A.png"], split[f"train/{b}_A.png"])
        for s, n in [("train", 120), ("val", 30), ("test", 50)]:
            self.assertEqual(
                Counter(k[-5] for k, v in rows if v == s), dict.fromkeys("ADGN", n)
            )
        self.assertTrue(all((s == "test") == k.startswith("test/") for k, s in rows))

    def test_alignment(self):
        a = np.eye(32, dtype="float32")
        for x, y, m in patches(
            (a, a, a), {"patch": 16, "patches_per_image": 4}, np.random.default_rng(42)
        ):
            np.testing.assert_equal(x, y)
            np.testing.assert_equal(x, m)
        rgb = np.zeros((32, 32, 3), "uint8")
        rgb[4:28, 4:28] = 80
        rgb[16, 16] = 0
        m = field(rgb)
        self.assertTrue(m[16, 16])
        self.assertFalse(m[0, 0])
