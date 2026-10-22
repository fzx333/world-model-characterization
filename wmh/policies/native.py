from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


class NativePolicy(CachePolicy):
    """The model's own cache behavior, untouched (RQ1 baselines, HY-World's retrieval memory)."""

    name = "native"
    external = False

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        return [c.idx for c in cached]
