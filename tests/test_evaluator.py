from __future__ import annotations

import numpy as np

from bench.evaluator import evaluate_place_recognition


def test_evaluator_recall_perfect_cosine() -> None:
    db_desc = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    q_desc = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    db_pos = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
    q_pos = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float64)
    positives = [[0], [1]]

    out = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        metric="cosine",
        topk=2,
    )

    assert out["recall@1"] == 1.0
    assert out["recall@1%"] == 1.0
    assert "mAP" in out
    assert out["mAP"] == 1.0


def test_evaluator_recall_l2_partial() -> None:
    db_desc = np.asarray(
        [
            [0.0, 0.0],
            [10.0, 10.0],
            [20.0, 20.0],
        ],
        dtype=np.float32,
    )
    q_desc = np.asarray(
        [
            [0.1, 0.1],
            [19.0, 19.0],
        ],
        dtype=np.float32,
    )
    db_pos = np.asarray([[0, 0], [10, 10], [20, 20]], dtype=np.float64)
    q_pos = np.asarray([[0, 0], [20, 20]], dtype=np.float64)
    positives = [[0], [1]]

    out = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        metric="l2",
        topk=2,
    )

    assert out["recall@1"] == 0.5
    assert out["recall@1%"] == 0.5


def test_evaluator_ignores_empty_positives() -> None:
    db_desc = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    q_desc = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    db_pos = np.asarray([[0, 0], [1, 1]], dtype=np.float64)
    q_pos = np.asarray([[0, 0], [1, 1]], dtype=np.float64)
    positives = [[0], []]

    out = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        metric="cosine",
        topk=2,
    )

    assert out["num_valid_query"] == 1
    assert out["recall@1"] == 1.0
    assert out["recall@1%"] == 1.0
    assert abs(out["empty_positive_ratio"] - 0.5) < 1e-9
