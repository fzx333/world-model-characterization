from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from wmh.core.adapter import ChunkMeta

if TYPE_CHECKING:
    from wmh.workloads.schema import Workload


class CachePolicy(ABC):
    """Decides which cached chunks the next chunk may attend to (the rest are evicted)."""

    name: str = "base"
    external: bool = True   # False = let the model manage its own cache (adapter.apply_policy not called)

    def __init__(self, **params):
        self.params = params

    def reset(self, workload: Workload, seed: int) -> None:
        """Start of a session (called by the runner after `adapter.reset`). Policies that need the
        workload (e.g. the upcoming chunk's commanded pose) or a seeded RNG set them up here."""

    @abstractmethod
    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        """Return the idx values of chunks to keep, given the cache before generating chunk `step`."""
