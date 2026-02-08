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

    def test_build_positives_with_yaw_constraint_deg(self) -> None:
        db_pos = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
        q_pos = np.asarray([[0.2, 0.1]], dtype=np.float64)
        db_yaw = np.asarray([0.0, 90.0], dtype=np.float64)
        q_yaw = np.asarray([10.0], dtype=np.float64)

        positives = build_positives(
            q_pos=q_pos,
            db_pos=db_pos,
            radius_m=5.0,
            use_dim="xy",
            q_yaw=q_yaw,
            db_yaw=db_yaw,
            max_yaw_diff_deg=20.0,
            yaw_unit="deg",
        )

        self.assertEqual(positives, [[0]])

    def test_build_positives_with_yaw_constraint_rad_wrap(self) -> None:
        db_pos = np.asarray([[0.0, 0.0], [0.5, 0.0]], dtype=np.float64)
        q_pos = np.asarray([[0.0, 0.0]], dtype=np.float64)
        db_yaw = np.asarray([np.deg2rad(179.0), np.deg2rad(20.0)], dtype=np.float64)
        q_yaw = np.asarray([np.deg2rad(-179.0)], dtype=np.float64)

        positives = build_positives(
            q_pos=q_pos,
            db_pos=db_pos,
            radius_m=2.0,
            use_dim="xy",
            q_yaw=q_yaw,
            db_yaw=db_yaw,
            max_yaw_diff_deg=5.0,
            yaw_unit="rad",
        )

        self.assertEqual(positives, [[0]])

    def test_yaw_filter_requires_full_inputs(self) -> None:
        db_pos = np.asarray([[0.0, 0.0]], dtype=np.float64)
        q_pos = np.asarray([[0.0, 0.0]], dtype=np.float64)

        with self.assertRaises(ValueError):
            build_positives(
                q_pos=q_pos,
                db_pos=db_pos,
                radius_m=1.0,
                use_dim="xy",
                q_yaw=np.asarray([0.0], dtype=np.float64),
                db_yaw=None,
                max_yaw_diff_deg=30.0,
            )

    def test_empty_positive_ratio(self) -> None:
        positives = [[1, 2], [], [0], []]
        ratio = empty_positive_ratio(positives)
        self.assertAlmostEqual(ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
