from __future__ import annotations

from typing import Literal

import numpy as np


UseDim = Literal["xy", "xyz"]


def build_positives(
    q_pos: np.ndarray,
    db_pos: np.ndarray,
    radius_m: float,
    use_dim: UseDim = "xy",
) -> list[list[int]]:
    """Build positive db indices for each query by Euclidean distance."""
    if q_pos.ndim != 2 or db_pos.ndim != 2:
        raise ValueError("q_pos and db_pos must be 2D arrays")
    if q_pos.shape[1] < 2 or db_pos.shape[1] < 2:
        raise ValueError("q_pos and db_pos must have at least 2 columns")
    if use_dim not in {"xy", "xyz"}:
        raise ValueError("use_dim must be either 'xy' or 'xyz'")
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")

    dim = 2 if use_dim == "xy" else 3
    if q_pos.shape[1] < dim or db_pos.shape[1] < dim:
        raise ValueError(f"Requested {use_dim} but position arrays do not have {dim} columns")

    q_used = q_pos[:, :dim].astype(np.float64, copy=False)
    db_used = db_pos[:, :dim].astype(np.float64, copy=False)

    positives: list[list[int]] = []
    radius_sq = float(radius_m * radius_m)

    for q in q_used:
        diff = db_used - q[None, :]
        dist_sq = np.sum(diff * diff, axis=1)
        idx = np.flatnonzero(dist_sq <= radius_sq)
        positives.append([int(v) for v in idx.tolist()])

    return positives


def empty_positive_ratio(positives: list[list[int]]) -> float:
    if not positives:
        return 0.0
    empty = sum(1 for p in positives if len(p) == 0)
    return float(empty) / float(len(positives))


def positives_stats(positives: list[list[int]]) -> dict[str, float | int]:
    """Return simple aggregate statistics for positives lists."""
    total = len(positives)
    empty = sum(1 for row in positives if len(row) == 0)
    avg = float(np.mean(np.asarray([len(row) for row in positives], dtype=np.float64))) if positives else 0.0
    return {
        "num_query": int(total),
        "num_empty": int(empty),
        "empty_ratio": float(empty / total) if total > 0 else 0.0,
        "avg_positives_per_query": float(avg),
    }
