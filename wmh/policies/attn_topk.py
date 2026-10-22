from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


class AttnTopKPolicy(CachePolicy):
    """RQ3: sinks + recent window + the `k` older chunks with the highest recent attention mass."""

    name = "attn_topk"

    def __init__(self, sink: int = 1, window: int = 4, k: int = 4):
        super().__init__(sink=sink, window=window, k=k)
        self.sink, self.window, self.k = sink, window, k

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        # TODO: needs attention mass per chunk fed back from AttentionHooks
        raise NotImplementedError
