from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml


class TestProtocolRuntime(unittest.TestCase):
    def test_run_protocol_writes_runtime_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            db_manifest = root / "manifest_db.json"
            q_manifest = root / "manifest_q.json"
            db_desc = root / "db_desc.npy"
            q_desc = root / "q_desc.npy"
            protocol = root / "protocol.yaml"
            run_name = "ut_runtime"

            db_items = [
                {"id": "db0", "path": "db0.bin", "pos": [0.0, 0.0, 0.0]},
                {"id": "db1", "path": "db1.bin", "pos": [10.0, 0.0, 0.0]},
            ]
            q_items = [
                {"id": "q0", "path": "q0.bin", "pos": [0.5, 0.0, 0.0]},
            ]
            db_manifest.write_text(json.dumps(db_items), encoding="utf-8")
            q_manifest.write_text(json.dumps(q_items), encoding="utf-8")

            np.save(db_desc, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
            np.save(q_desc, np.asarray([[1.0, 0.0]], dtype=np.float32))

            payload = {
                "name": "ut_cross_dataset",
                "type": "cross_dataset",
                "train_domain": "oxford",
                "test_domain": "oxford",
                "prepare": {"oxford": {}},
                "paths": {
                    "db_manifest": str(db_manifest),
                    "q_manifest": str(q_manifest),
                },
                "descriptors": {
                    "db": str(db_desc),
                    "q": str(q_desc),
                },
                "retrieval": {
                    "metric": "cosine",
                    "positives_radius_m": 1.0,
                    "use_dim": "xy",
                    "topk": 2,
                    "batch_size": 8,
                    "compute_map": True,
                },
            }
            protocol.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

            repo_root = Path(__file__).resolve().parents[1]
            subprocess.run(
                [
                    "python3",
                    "scripts/run_protocol.py",
                    "--protocol",
                    str(protocol),
                    "--run_name",
                    run_name,
                ],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )

            metrics_path = repo_root / "runs" / run_name / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertIn("runtime_ms", metrics)
            self.assertIn("total", metrics["runtime_ms"])
            self.assertGreaterEqual(float(metrics["runtime_ms"]["total"]), 0.0)

            # Cleanup test artifact in workspace runs/
            metrics_path.unlink()
            metrics_path.parent.rmdir()


if __name__ == "__main__":
    unittest.main()
