from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy

SOURCES = ("sink", "recent", "retrieved")


class ContextSourcesPolicy(CachePolicy):
    """Keep only the context chunks that come from the enabled sources (an ablation of
    HY-World's reconstituted context: chunk 0, the 3 most recent chunks, the retrieved chunk).

    For adapters that choose their context inside `step()` (`context_in_step`): the adapter tags
    each candidate with `extra["sources"]`, the roles it plays in the model's own selection, and
    calls `select` on them every chunk. A chunk is kept if any of its roles is enabled, so chunk 0
    while it is still one of the 3 most recent stays under `recent`, and `sink` only decides whether
    it stays after that. With every source on, this is the model's native context.
    """

    name = "ctx_sources"

    def __init__(self, sink: int = 1, recent: int = 1, retrieved: int = 1):
        super().__init__(sink=sink, recent=recent, retrieved=retrieved)
        self.sources = {s for s, on in zip(SOURCES, (sink, recent, retrieved)) if on}

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        keep = []
        for c in cached:
            roles = c.extra.get("sources")
            if not roles:
                raise ValueError(f"chunk {c.idx} has no extra['sources']: ctx_sources needs an adapter "
                                 "that tags its context by source (HY-World)")
            if self.sources & set(roles):
                keep.append(c.idx)
        return keep
