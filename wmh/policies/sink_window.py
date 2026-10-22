from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


class SinkWindowPolicy(CachePolicy):
    """Keep sink chunks plus the `window` most recent chunks.

    Sinks are chunks the adapter flags `is_sink` (conditioning frames) plus the
    `sink` oldest generated chunks.
    """

    name = "sink_window"

    def __init__(self, sink: int = 1, window: int = 8):
        super().__init__(sink=sink, window=window)
        self.sink = sink
        self.window = window

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        flagged = [c.idx for c in cached if c.is_sink]
        rest = [c.idx for c in cached if not c.is_sink]
        recent = rest[-self.window:] if self.window > 0 else []
        keep = set(flagged) | set(rest[:self.sink]) | set(recent)
        return [c.idx for c in cached if c.idx in keep]
