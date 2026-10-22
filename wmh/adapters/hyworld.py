"""HY-World 1.5: reconstituted context memory (retrieves selected past chunks per 16-frame chunk).

Runs with its built-in memory only (native policy); apply_policy is not supported.
cached_chunks() should report what the retrieval selected for the current chunk.
Upstream: third_party/HY-World
"""

from __future__ import annotations

from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput


class HYWorldAdapter(ModelAdapter):
    name = "hyworld"

    def load(self) -> None:
        # TODO
        raise NotImplementedError

    def reset(self, workload, seed: int) -> None:
        # TODO
        raise NotImplementedError

    def step(self, actions: dict, timer) -> StepOutput:
        # TODO: also time the retrieval phase separately
        raise NotImplementedError

    def cached_chunks(self) -> list[ChunkMeta]:
        # TODO
        raise NotImplementedError

    def kv_cache_bytes(self) -> int:
        # TODO
        raise NotImplementedError

    def attention_modules(self) -> list:
        # TODO
        return []

    def phases(self) -> list[str]:
        return ["retrieve", "denoise", "cache_update", "vae_decode"]
