from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


def sink_window_slots(cached: list[ChunkMeta], sink: int, window: int) -> tuple[set[int], list[int]]:
    """The chunks `sink_window` keeps (flagged sinks, the `sink` oldest generated chunks, the `window`
    most recent ones), and the other candidates, oldest first: what policies that add k extra slots
    (`view_overlap`, `coverage`) choose from."""
    flagged = [c.idx for c in cached if c.is_sink]
    rest = [c.idx for c in cached if not c.is_sink]
    base = set(flagged) | set(rest[:sink]) | set(rest[-window:] if window > 0 else [])
    return base, [i for i in rest if i not in base]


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
        keep, _ = sink_window_slots(cached, self.sink, self.window)
        return [c.idx for c in cached if c.idx in keep]
