from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


class FullHistoryPolicy(CachePolicy):
    """Keep every chunk ever generated. Requires the adapter to grow the cache beyond its native size."""

    name = "full"

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        return [c.idx for c in cached]
