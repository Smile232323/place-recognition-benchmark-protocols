from __future__ import annotations

import unittest

import numpy as np

from bench.evaluator import evaluate_place_recognition


class TestEvaluatorL2(unittest.TestCase):
    def test_recall_at_1_percent_differs_from_recall1(self) -> None:
        n_db = 200
        db_desc = np.zeros((n_db, 2), dtype=np.float32)
        db_desc[:, 1] = np.linspace(0.1, 20.0, n_db, dtype=np.float32)

        db_desc[0] = np.array([0.0, 0.0], dtype=np.float32)
        db_desc[1] = np.array([0.1, 0.0], dtype=np.float32)

        q_desc = np.array([[0.01, 0.0]], dtype=np.float32)

        db_pos = np.zeros((n_db, 3), dtype=np.float64)
        q_pos = np.zeros((1, 3), dtype=np.float64)

        positives = [[1]]

        out = evaluate_place_recognition(
            db_desc=db_desc,
            q_desc=q_desc,
            db_pos=db_pos,
            q_pos=q_pos,
            positives=positives,
            metric="l2",
            topk=5,
        )

        self.assertEqual(out["one_percent_k"], 2)
        self.assertAlmostEqual(out["recall@1"], 0.0)
        self.assertAlmostEqual(out["recall@1%"], 1.0)


if __name__ == "__main__":
    unittest.main()
