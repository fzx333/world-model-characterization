from __future__ import annotations

from abc import ABC, abstractmethod

from wmh.core.adapter import ChunkMeta


class CachePolicy(ABC):
    """Decides which cached chunks the next chunk may attend to (the rest are evicted)."""

    name: str = "base"
    external: bool = True   # False = let the model manage its own cache (adapter.apply_policy not called)

    def __init__(self, **params):
        self.params = params

    @abstractmethod
    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        """Return the idx values of chunks to keep, given the cache before generating chunk `step`."""
