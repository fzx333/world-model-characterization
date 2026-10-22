"""Wraps a model's attention modules for timing and (RQ3) attention-mass capture.

Only active in `instrumented` mode. Wrapping may break torch.compile / CUDA
graphs in upstream code; adapters should disable those when instrumented.
"""

from __future__ import annotations


class AttentionHooks:
    def __init__(self, modules: list, time_attention: bool = True, capture_mass: bool = False):
        self.modules = modules
        self.time_attention = time_attention
        self.capture_mass = capture_mass

    def install(self) -> None:
        # TODO: wrap each module's forward (or the attention fn it calls) with CUDA events
        raise NotImplementedError

    def remove(self) -> None:
        # TODO: restore original forwards
        raise NotImplementedError

    def attn_ms(self) -> float:
        """Total attention time for the last chunk (call after ChunkTimer.results syncs)."""
        # TODO
        raise NotImplementedError

    def attention_mass_by_chunk(self) -> dict[int, float]:
        """RQ3: fraction of query attention mass landing on each cached chunk idx.

        Needs the softmax weights, which fused kernels do not expose; likely
        computed on a sampled subset of heads/queries with an explicit softmax.
        """
        # TODO
        raise NotImplementedError

    def reset(self) -> None:
        # TODO: clear per-chunk accumulators
        raise NotImplementedError
