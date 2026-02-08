from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Sample:
    """Unified sample description used by all dataset adapters."""

    id: str
    path: str
    pos: list[float]
    timestamp: float | None = None
    npoints: int | None = None
    bucket: str | None = None
    dynamic_ratio: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "path": self.path,
            "pos": [float(v) for v in self.pos],
        }
        if self.timestamp is not None:
            payload["timestamp"] = float(self.timestamp)
        if self.npoints is not None:
            payload["npoints"] = int(self.npoints)
        if self.bucket is not None:
            payload["bucket"] = self.bucket
        if self.dynamic_ratio is not None:
            payload["dynamic_ratio"] = float(self.dynamic_ratio)
        if self.extra:
            payload.update(self.extra)
        return payload

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Sample":
        reserved = {
            "id",
            "path",
            "pos",
            "timestamp",
            "npoints",
            "bucket",
            "dynamic_ratio",
        }
        extra = {k: v for k, v in data.items() if k not in reserved}
        return Sample(
            id=str(data["id"]),
            path=str(data["path"]),
            pos=[float(v) for v in data["pos"]],
            timestamp=float(data["timestamp"]) if data.get("timestamp") is not None else None,
            npoints=int(data["npoints"]) if data.get("npoints") is not None else None,
            bucket=str(data["bucket"]) if data.get("bucket") is not None else None,
            dynamic_ratio=(
                float(data["dynamic_ratio"]) if data.get("dynamic_ratio") is not None else None
            ),
            extra=extra,
        )


@dataclass
class Database:
    """Database split used in retrieval."""

    name: str
    samples: list[Sample]


@dataclass
class Query:
    """Query split used in retrieval."""

    name: str
    samples: list[Sample]


def samples_to_dicts(samples: list[Sample]) -> list[dict[str, Any]]:
    """Serialize a list of samples to plain dictionaries."""
    return [sample.to_dict() for sample in samples]


def samples_from_dicts(payload: list[dict[str, Any]]) -> list[Sample]:
    """Deserialize sample dictionaries produced by manifests."""
    return [Sample.from_dict(item) for item in payload]
