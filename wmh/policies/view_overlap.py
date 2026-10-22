from __future__ import annotations

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy


class ViewOverlapPolicy(CachePolicy):
    """RQ3: sinks + recent window + the `k` older chunks whose camera view overlaps the upcoming pose most."""

    name = "view_overlap"

    def __init__(self, sink: int = 1, window: int = 4, k: int = 4):
        super().__init__(sink=sink, window=window, k=k)
        self.sink, self.window, self.k = sink, window, k

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        # TODO: score ChunkMeta.pose against the workload pose at `step` (frustum overlap / FOV-based)
        raise NotImplementedError
