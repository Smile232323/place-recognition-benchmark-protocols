from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ExtractionRequest:
    repo_root: str
    ckpt: str
    manifest_path: str
    out_path: str
    ids_out_path: str
    device: str = "auto"
    batch_size: int = 8
    fp16: bool = False
    config: str | None = None
    model_config: str | None = None
    num_points: int = 4096
    quantization_size: float = 0.01


@dataclass
class ExtractionResult:
    descriptors: np.ndarray
    ids: list[str]


class BaselineWrapper(ABC):
    name: str

    @abstractmethod
    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        raise NotImplementedError
