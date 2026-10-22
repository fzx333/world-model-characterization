"""Matrix-Game 2.0: short sliding window (6 latent frames), trained on short clips.

Small-window baseline; supports external policies to test larger windows on revisit workloads.
Upstream: third_party/Matrix-Game
"""

from __future__ import annotations

from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput


class MatrixGameAdapter(ModelAdapter):
    name = "matrixgame"

    def load(self) -> None:
        # TODO
        raise NotImplementedError

    def reset(self, workload, seed: int) -> None:
        # TODO
        raise NotImplementedError

    def step(self, actions: dict, timer) -> StepOutput:
        # TODO: translate canonical actions -> keyboard/mouse conditioning
        raise NotImplementedError

    def cached_chunks(self) -> list[ChunkMeta]:
        # TODO
        raise NotImplementedError

    def apply_policy(self, keep: list[int]) -> None:
        # TODO: requires replacing the fixed-size rolling cache with a growable one
        raise NotImplementedError

    def kv_cache_bytes(self) -> int:
        # TODO
        raise NotImplementedError

    def attention_modules(self) -> list:
        # TODO
        return []
