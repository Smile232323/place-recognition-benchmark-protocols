from __future__ import annotations

import unittest

import numpy as np

from bench.positives import build_positives, empty_positive_ratio


class TestPositives(unittest.TestCase):
    def test_build_positives_xy(self) -> None:
        db_pos = np.asarray([[0.0, 0.0], [10.0, 10.0], [30.0, 30.0]], dtype=np.float64)
        q_pos = np.asarray([[1.0, 1.0], [29.0, 29.0]], dtype=np.float64)

        positives = build_positives(q_pos=q_pos, db_pos=db_pos, radius_m=5.0, use_dim="xy")

        self.assertEqual(positives, [[0], [2]])

    def test_empty_positive_ratio(self) -> None:
        positives = [[1, 2], [], [0], []]
        ratio = empty_positive_ratio(positives)
        self.assertAlmostEqual(ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
