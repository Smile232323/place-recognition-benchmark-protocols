from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench.baselines.casspr_wrapper import CASSPRWrapper
from bench.baselines.transloc3d_wrapper import (
    _load_py_config_dict,
    _strip_prefix_if_present,
)


class TestBaselineWrapperUtils(unittest.TestCase):
    def test_transloc_config_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base_cfg.py"
            child = root / "child_cfg.py"

            base.write_text(
                "model_type = 'TransLoc3D'\n"
                "model_cfg = dict(a=1, nested=dict(x=1, y=2))\n",
                encoding="utf-8",
            )
            child.write_text(
                "_base_ = './base_cfg.py'\n"
                "model_cfg = dict(nested=dict(x=9), b=3)\n",
                encoding="utf-8",
            )

            cfg = _load_py_config_dict(child)
            self.assertEqual(cfg["model_type"], "TransLoc3D")
            self.assertEqual(cfg["model_cfg"]["a"], 1)
            self.assertEqual(cfg["model_cfg"]["b"], 3)
            self.assertEqual(cfg["model_cfg"]["nested"]["x"], 9)
            self.assertEqual(cfg["model_cfg"]["nested"]["y"], 2)

    def test_strip_prefix(self) -> None:
        state = {
            "module.layer.weight": np.zeros((1,), dtype=np.float32),
            "module.layer.bias": np.zeros((1,), dtype=np.float32),
        }
        out = _strip_prefix_if_present(state, "module.")
        self.assertIn("layer.weight", out)
        self.assertIn("layer.bias", out)
        self.assertNotIn("module.layer.weight", out)

    def test_casspr_load_points_npy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pc.npy"
            points = np.asarray(
                [
                    [1.0, 2.0, 3.0, 0.1],
                    [4.0, 5.0, 6.0, 0.2],
                ],
                dtype=np.float32,
            )
            np.save(p, points)

            xyz = CASSPRWrapper._load_points(str(p), num_points=3, prefer_four=False)
            self.assertEqual(xyz.shape, (3, 3))
            np.testing.assert_allclose(xyz[0], np.asarray([1.0, 2.0, 3.0], dtype=np.float32))

            xyzi = CASSPRWrapper._load_points(str(p), num_points=1, prefer_four=True)
            self.assertEqual(xyzi.shape, (1, 4))
            np.testing.assert_allclose(xyzi[0], np.asarray([1.0, 2.0, 3.0, 0.1], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
