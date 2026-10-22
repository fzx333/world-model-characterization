"""LingBot-World-Fast: block-causal attention with a configurable KV cache.

Primary testbed for cache-budget sweeps (RQ2/RQ3); supports external policies.
Upstream: third_party/lingbot-world
"""

from __future__ import annotations

from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput


class LingBotAdapter(ModelAdapter):
    name = "lingbot"

    def load(self) -> None:
        # TODO: add third_party/lingbot-world to sys.path, build pipeline from self.cfg["ckpt"]
        raise NotImplementedError

    def reset(self, workload, seed: int) -> None:
        # TODO
        raise NotImplementedError

    def step(self, actions: dict, timer) -> StepOutput:
        # TODO: translate canonical actions -> LingBot conditioning; wrap denoise / cache_update / vae_decode
        raise NotImplementedError

    def cached_chunks(self) -> list[ChunkMeta]:
        # TODO
        raise NotImplementedError

    def apply_policy(self, keep: list[int]) -> None:
        # TODO: evict K/V for chunks not in keep; keep original RoPE positions
        raise NotImplementedError

    def kv_cache_bytes(self) -> int:
        # TODO
        raise NotImplementedError

    def attention_modules(self) -> list:
        # TODO
        return []
