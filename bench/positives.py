from __future__ import annotations

from typing import Literal

import numpy as np


UseDim = Literal["xy", "xyz"]
YawUnit = Literal["deg", "rad"]


def _to_1d_float(name: str, values: np.ndarray | None, expected_len: int) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} length mismatch: expected {expected_len}, got {arr.shape[0]}"
        )
    return arr


def _angular_diff_deg(a_deg: np.ndarray, b_deg: float) -> np.ndarray:
    wrapped = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return np.abs(wrapped)


def build_positives(
    q_pos: np.ndarray,
    db_pos: np.ndarray,
    radius_m: float,
    use_dim: UseDim = "xy",
    q_yaw: np.ndarray | None = None,
    db_yaw: np.ndarray | None = None,
    max_yaw_diff_deg: float | None = None,
    yaw_unit: YawUnit = "deg",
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
    if yaw_unit not in {"deg", "rad"}:
        raise ValueError("yaw_unit must be either 'deg' or 'rad'")

    dim = 2 if use_dim == "xy" else 3
    if q_pos.shape[1] < dim or db_pos.shape[1] < dim:
        raise ValueError(f"Requested {use_dim} but position arrays do not have {dim} columns")

    use_yaw_filter = (
        q_yaw is not None
        or db_yaw is not None
        or max_yaw_diff_deg is not None
    )
    if use_yaw_filter:
        if q_yaw is None or db_yaw is None:
            raise ValueError(
                "q_yaw and db_yaw must both be provided when yaw filtering is enabled"
            )
        if max_yaw_diff_deg is None:
            raise ValueError("max_yaw_diff_deg must be set when yaw filtering is enabled")
        if max_yaw_diff_deg < 0.0 or max_yaw_diff_deg > 180.0:
            raise ValueError("max_yaw_diff_deg must be in [0, 180]")

    q_used = q_pos[:, :dim].astype(np.float64, copy=False)
    db_used = db_pos[:, :dim].astype(np.float64, copy=False)

    q_yaw_used = _to_1d_float("q_yaw", q_yaw, q_used.shape[0])
    db_yaw_used = _to_1d_float("db_yaw", db_yaw, db_used.shape[0])
    if use_yaw_filter:
        assert q_yaw_used is not None
        assert db_yaw_used is not None
        if yaw_unit == "rad":
            q_yaw_used = np.rad2deg(q_yaw_used)
            db_yaw_used = np.rad2deg(db_yaw_used)

    positives: list[list[int]] = []
    radius_sq = float(radius_m * radius_m)

    for query_index, q in enumerate(q_used):
        diff = db_used - q[None, :]
        dist_sq = np.sum(diff * diff, axis=1)
        mask = dist_sq <= radius_sq
        if use_yaw_filter:
            assert q_yaw_used is not None
            assert db_yaw_used is not None
            yaw_diff = _angular_diff_deg(db_yaw_used, q_yaw_used[query_index])
            mask = np.logical_and(mask, yaw_diff <= float(max_yaw_diff_deg))

        idx = np.flatnonzero(mask)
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
