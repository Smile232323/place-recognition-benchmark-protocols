from __future__ import annotations

import unittest

import numpy as np

from bench.evaluator import evaluate_place_recognition


class TestEvaluatorCosine(unittest.TestCase):
    def test_recall_perfect_match(self) -> None:
        db_desc = np.eye(3, dtype=np.float32)
        q_desc = np.eye(3, dtype=np.float32)
        db_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
        q_pos = db_pos.copy()
        positives = [[0], [1], [2]]

        out = evaluate_place_recognition(
            db_desc=db_desc,
            q_desc=q_desc,
            db_pos=db_pos,
            q_pos=q_pos,
            positives=positives,
            metric="cosine",
            topk=3,
        )

        self.assertAlmostEqual(out["recall@1"], 1.0)
        self.assertAlmostEqual(out["recall@1%"], 1.0)
        self.assertAlmostEqual(out["mAP"], 1.0)


if __name__ == "__main__":
    unittest.main()
