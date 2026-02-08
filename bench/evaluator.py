from __future__ import annotations

from typing import Any, Literal

import numpy as np

from .metrics import QueryEval, mean_average_precision, recall_at_k

MetricName = Literal["cosine", "l2"]


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    out = x / norms.astype(x.dtype, copy=False)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _validate_inputs(
    db_desc: np.ndarray,
    q_desc: np.ndarray,
    db_pos: np.ndarray,
    q_pos: np.ndarray,
    positives: list[list[int]],
    q_ids: list[str] | None,
    db_ids: list[str] | None,
) -> None:
    if db_desc.ndim != 2 or q_desc.ndim != 2:
        raise ValueError("db_desc and q_desc must be 2D arrays")
    if db_desc.shape[1] != q_desc.shape[1]:
        raise ValueError(
            f"Descriptor dimension mismatch: db={db_desc.shape[1]}, q={q_desc.shape[1]}"
        )
    if db_pos.ndim != 2 or q_pos.ndim != 2:
        raise ValueError("db_pos and q_pos must be 2D arrays")
    if db_pos.shape[0] != db_desc.shape[0]:
        raise ValueError("db_pos length must match db_desc")
    if q_pos.shape[0] != q_desc.shape[0]:
        raise ValueError("q_pos length must match q_desc")
    if db_pos.shape[1] not in (2, 3) or q_pos.shape[1] not in (2, 3):
        raise ValueError("db_pos/q_pos second dimension must be 2 or 3")
    if len(positives) != q_desc.shape[0]:
        raise ValueError("positives length must match number of queries")
    if q_ids is not None and len(q_ids) != q_desc.shape[0]:
        raise ValueError("q_ids length must match number of queries")
    if db_ids is not None and len(db_ids) != db_desc.shape[0]:
        raise ValueError("db_ids length must match number of database samples")


def _topk_retrieval(
    db_desc: np.ndarray,
    q_desc: np.ndarray,
    topk: int,
    metric: MetricName,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_db = db_desc.shape[0]
    n_q = q_desc.shape[0]
    if n_db == 0:
        raise ValueError("db_desc is empty")
    if n_q == 0:
        return (
            np.empty((0, topk), dtype=np.int64),
            np.empty((0, topk), dtype=np.float32),
        )

    k = min(max(1, topk), n_db)
    all_indices = np.empty((n_q, k), dtype=np.int64)
    all_scores = np.empty((n_q, k), dtype=np.float32)

    db_desc_work = db_desc.astype(np.float32, copy=False)
    q_desc_work = q_desc.astype(np.float32, copy=False)
    db_desc_work = np.nan_to_num(db_desc_work, nan=0.0, posinf=0.0, neginf=0.0)
    q_desc_work = np.nan_to_num(q_desc_work, nan=0.0, posinf=0.0, neginf=0.0)

    if metric == "cosine":
        db_desc_work = _normalize_rows(db_desc_work)
        q_desc_work = _normalize_rows(q_desc_work)
    elif metric != "l2":
        raise ValueError(f"Unsupported metric: {metric}")

    db_sq_norm = None
    if metric == "l2":
        db_sq_norm = np.sum(db_desc_work * db_desc_work, axis=1)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        q_batch = q_desc_work[start:end]

        if metric == "cosine":
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                score_matrix = np.matmul(q_batch, db_desc_work.T)
            score_matrix = np.nan_to_num(score_matrix, nan=-1e9, posinf=1e9, neginf=-1e9)
            part = np.argpartition(-score_matrix, kth=k - 1, axis=1)[:, :k]
            part_scores = np.take_along_axis(score_matrix, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
        else:
            assert db_sq_norm is not None
            q_sq_norm = np.sum(q_batch * q_batch, axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                dist_matrix = q_sq_norm + db_sq_norm[None, :] - 2.0 * np.matmul(q_batch, db_desc_work.T)
            dist_matrix = np.nan_to_num(dist_matrix, nan=1e9, posinf=1e9, neginf=0.0)
            dist_matrix = np.maximum(dist_matrix, 0.0)
            part = np.argpartition(dist_matrix, kth=k - 1, axis=1)[:, :k]
            part_scores = np.take_along_axis(dist_matrix, part, axis=1)
            order = np.argsort(part_scores, axis=1)

        sorted_indices = np.take_along_axis(part, order, axis=1)
        sorted_scores = np.take_along_axis(part_scores, order, axis=1)
        all_indices[start:end] = sorted_indices.astype(np.int64)
        all_scores[start:end] = sorted_scores.astype(np.float32)

    return all_indices, all_scores


def evaluate_place_recognition(
    db_desc: np.ndarray,
    q_desc: np.ndarray,
    db_pos: np.ndarray,
    q_pos: np.ndarray,
    positives: list[list[int]],
    q_ids: list[str] | None = None,
    db_ids: list[str] | None = None,
    metric: MetricName = "cosine",
    topk: int = 25,
    batch_size: int = 1024,
    compute_map: bool = True,
) -> dict[str, Any]:
    """Evaluate place recognition from descriptors and positive pairs.

    Returns metrics and per-query top-k results for downstream analysis.
    """
    _validate_inputs(db_desc, q_desc, db_pos, q_pos, positives, q_ids, db_ids)

    n_db = int(db_desc.shape[0])
    one_percent_k = max(1, int(np.floor(0.01 * n_db)))
    eval_topk = max(1, topk, one_percent_k)

    ranked_indices, ranked_scores = _topk_retrieval(
        db_desc=db_desc,
        q_desc=q_desc,
        topk=eval_topk,
        metric=metric,
        batch_size=batch_size,
    )

    shared_pos_dim = min(db_pos.shape[1], q_pos.shape[1])
    db_pos_work = db_pos[:, :shared_pos_dim]
    q_pos_work = q_pos[:, :shared_pos_dim]

    per_query_eval: list[QueryEval] = []
    per_query_payload: list[dict[str, Any]] = []

    for q_idx in range(q_desc.shape[0]):
        q_ranked = ranked_indices[q_idx]
        q_scores = ranked_scores[q_idx]
        q_positives = positives[q_idx]

        per_query_eval.append(
            QueryEval(
                query_index=q_idx,
                ranked_indices=q_ranked,
                ranked_scores=q_scores,
                positives=q_positives,
            )
        )

        topk_pos_dist = np.linalg.norm(db_pos_work[q_ranked] - q_pos_work[q_idx], axis=1)
        top1_hit = bool(q_ranked[0] in set(q_positives)) if q_positives else False

        per_query_payload.append(
            {
                "query_index": q_idx,
                "query_id": q_ids[q_idx] if q_ids is not None else str(q_idx),
                "positives": [int(v) for v in q_positives],
                "top1_is_positive": top1_hit,
                "topk_indices": [int(v) for v in q_ranked.tolist()],
                "topk_ids": (
                    [db_ids[int(v)] for v in q_ranked.tolist()]
                    if db_ids is not None
                    else [str(int(v)) for v in q_ranked.tolist()]
                ),
                "topk_scores": [float(v) for v in q_scores.tolist()],
                "topk_pos_distance": [float(v) for v in topk_pos_dist.tolist()],
            }
        )

    recall_1 = recall_at_k(per_query_eval, 1)
    recall_1_percent = recall_at_k(per_query_eval, one_percent_k)
    map_value = mean_average_precision(per_query_eval) if compute_map else None

    empty_count = sum(1 for p in positives if len(p) == 0)
    valid_count = len(positives) - empty_count

    result: dict[str, Any] = {
        "metric": metric,
        "num_db": int(db_desc.shape[0]),
        "num_query": int(q_desc.shape[0]),
        "num_valid_query": int(valid_count),
        "empty_positive_ratio": float(empty_count / len(positives) if positives else 0.0),
        "one_percent_k": int(one_percent_k),
        "topk": int(eval_topk),
        "recall@1": float(recall_1),
        "recall@1%": float(recall_1_percent),
        "per_query": per_query_payload,
    }
    if map_value is not None:
        result["mAP"] = float(map_value)

    return result
