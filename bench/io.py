from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import Sample, samples_from_dicts, samples_to_dicts


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=indent)


def load_manifest(path: str | Path) -> list[Sample]:
    payload = load_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"Manifest must be a list, got {type(payload)!r}: {path}")
    return samples_from_dicts(payload)


def save_manifest(path: str | Path, samples: list[Sample], indent: int = 2) -> None:
    save_json(path=path, payload=samples_to_dicts(samples), indent=indent)
