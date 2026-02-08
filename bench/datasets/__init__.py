"""Dataset adapters for Oxford and MulRan."""

from .mulran import MulRanAdapter, MulRanConfig
from .oxford import OxfordAdapter, OxfordConfig

__all__ = ["OxfordAdapter", "OxfordConfig", "MulRanAdapter", "MulRanConfig"]
