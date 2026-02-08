from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class QueryEval:
    """Per-query retrieval output used for aggregate metrics."""

    query_index: int
    ranked_indices: np.ndarray
    ranked_scores: np.ndarray
    positives: list[int]


def _sorted_unique_ints(values: Sequence[int]) -> list[int]:
    return sorted({int(v) for v in values})


def _is_hit(indices: Sequence[int], positive_set: set[int]) -> bool:
    for idx in indices:
        if int(idx) in positive_set:
            return True
    return False


def recall_at_k(per_query: Sequence[QueryEval], k: int) -> float:
    """Recall@k over queries that have at least one positive."""
    valid = 0
    hits = 0
    for item in per_query:
        if not item.positives:
            continue
        valid += 1
        positive_set = set(item.positives)
        if _is_hit(item.ranked_indices[:k], positive_set):
            hits += 1
    if valid == 0:
        return 0.0
    return float(hits) / float(valid)


def average_precision(ranked_indices: Sequence[int], positives: Sequence[int]) -> float:
    """Average precision for a single query."""
    positive_unique = _sorted_unique_ints(positives)
    if not positive_unique:
        return 0.0
    positive_set = set(positive_unique)
    hit_count = 0
    precision_sum = 0.0
    for rank, db_idx in enumerate(ranked_indices, start=1):
        if int(db_idx) in positive_set:
            hit_count += 1
            precision_sum += hit_count / float(rank)
    if hit_count == 0:
        return 0.0
    denom = min(len(positive_unique), len(ranked_indices))
    return precision_sum / float(denom)


def mean_average_precision(per_query: Sequence[QueryEval]) -> float | None:
    """mAP over queries with non-empty positives."""
    ap_values: list[float] = []
    for item in per_query:
        if not item.positives:
            continue
        ap_values.append(average_precision(item.ranked_indices, item.positives))
    if not ap_values:
        return None
    return float(np.mean(np.asarray(ap_values, dtype=np.float64)))


def precision_recall_curve(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build precision-recall curve arrays from binary labels and scores.

    Labels are expected as {0,1}. Higher score means more confident positive.
    """
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("labels and scores must be 1D arrays")
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("labels and scores must have same length")
    if labels.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    order = np.argsort(-scores)
    sorted_labels = labels[order].astype(np.int64)

    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)

    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)

    positives = np.sum(sorted_labels == 1)
    if positives == 0:
        recall = np.zeros_like(precision, dtype=np.float64)
    else:
        recall = tp.astype(np.float64) / float(positives)

    return precision.astype(np.float64), recall.astype(np.float64)


def fpr_at_95_recall(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute FPR at 95% recall for binary verification pairs.

    Returns None when unavailable (e.g., no positives or no negatives).
    """
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("labels and scores must be 1D arrays")
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("labels and scores must have same length")
    if labels.size == 0:
        return None

    positives = np.sum(labels == 1)
    negatives = np.sum(labels == 0)
    if positives == 0 or negatives == 0:
        return None

    order = np.argsort(-scores)
    sorted_labels = labels[order].astype(np.int64)

    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    recall = tp.astype(np.float64) / float(positives)

    valid = np.flatnonzero(recall >= 0.95)
    if valid.size == 0:
        return 1.0
    idx = int(valid[0])
    return float(fp[idx] / float(negatives))
