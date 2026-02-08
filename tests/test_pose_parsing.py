from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench.datasets.common import PoseParseConfig, parse_pose_file


class TestPoseParsing(unittest.TestCase):
    def test_parse_csv_with_custom_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pose_path = Path(tmp) / "poses.csv"
            pose_path.write_text(
                "t,easting,northing,alt\n"
                "100.0,1.0,2.0,3.0\n"
                "101.0,4.0,5.0,6.0\n",
                encoding="utf-8",
            )

            cfg = PoseParseConfig(
                pose_format="csv",
                csv_timestamp_col="t",
                csv_x_col="easting",
                csv_y_col="northing",
                csv_z_col="alt",
            )
            table = parse_pose_file(pose_path, cfg=cfg)

            self.assertEqual(len(table.timestamps), 2)
            np.testing.assert_allclose(table.pos, np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_parse_txt_with_custom_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pose_path = Path(tmp) / "poses.txt"
            pose_path.write_text(
                "100.0 0.0 1.0 2.0 3.0\n"
                "101.0 0.0 4.0 5.0 6.0\n",
                encoding="utf-8",
            )

            cfg = PoseParseConfig(
                pose_format="txt",
                txt_timestamp_index=0,
                txt_x_index=2,
                txt_y_index=3,
                txt_z_index=4,
            )
            table = parse_pose_file(pose_path, cfg=cfg)

            self.assertEqual(table.timestamps, [100.0, 101.0])
            np.testing.assert_allclose(table.pos, np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_parse_npy_with_custom_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pose_path = Path(tmp) / "poses.npy"
            data = np.asarray(
                [
                    [0.0, 100.0, 1.0, 2.0, 3.0],
                    [0.0, 101.0, 4.0, 5.0, 6.0],
                ],
                dtype=np.float64,
            )
            np.save(pose_path, data)

            cfg = PoseParseConfig(
                pose_format="npy",
                npy_timestamp_index=1,
                npy_x_index=2,
                npy_y_index=3,
                npy_z_index=4,
            )
            table = parse_pose_file(pose_path, cfg=cfg)

            self.assertEqual(table.timestamps, [100.0, 101.0])
            np.testing.assert_allclose(table.pos, np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


if __name__ == "__main__":
    unittest.main()
