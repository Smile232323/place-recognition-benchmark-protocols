from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .io import load_json, save_json
from .types import Sample


def load_manifest(path: str | Path) -> list[Sample]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Manifest must be a list, got: {type(data)}")
    return [Sample.from_dict(item) for item in data]


def save_manifest(path: str | Path, samples: Iterable[Sample]) -> None:
    save_json(path, [sample.to_dict() for sample in samples])


def manifest_ids(samples: list[Sample]) -> list[str]:
    return [sample.id for sample in samples]


def manifest_paths(samples: list[Sample]) -> list[str]:
    return [sample.path for sample in samples]


def manifest_pos(samples: list[Sample], dim: int | None = None) -> np.ndarray:
    arr = np.asarray([sample.pos for sample in samples], dtype=np.float64)
    if arr.size == 0:
        if dim is None:
            return np.zeros((0, 3), dtype=np.float64)
        return np.zeros((0, dim), dtype=np.float64)
    if dim is not None:
        if arr.shape[1] < dim:
            raise ValueError(f"Manifest positions have {arr.shape[1]} dims, requested {dim}")
        arr = arr[:, :dim]
    return arr


def filter_samples(samples: list[Sample], keep_indices: list[int]) -> list[Sample]:
    return [samples[idx] for idx in keep_indices]


def infer_buckets_from_npoints(
    samples: list[Sample],
    dense_thr: int,
    medium_thr: int,
) -> list[str]:
    if dense_thr <= medium_thr:
        raise ValueError("dense_thr must be greater than medium_thr")

    buckets: list[str] = []
    for sample in samples:
        npoints = sample.npoints
        if npoints is None:
            buckets.append(sample.bucket if sample.bucket is not None else "unknown")
            continue
        if npoints >= dense_thr:
            buckets.append("dense")
        elif npoints >= medium_thr:
            buckets.append("medium")
        else:
            buckets.append("sparse")
    return buckets
