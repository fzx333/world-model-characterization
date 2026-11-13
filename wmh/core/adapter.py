"""The interface every model adapter implements.

The runner only talks to models through this class. Everything model-specific
(imports, checkpoint loading, action encoding, cache internals) lives in
`wmh/adapters/<model>.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wmh.core.timing import ChunkTimer
    from wmh.workloads.schema import Workload


@dataclass
class ChunkMeta:
    """One generated chunk currently resident in the KV cache."""

    idx: int                 # chunk index in the session (0 = first generated chunk)
    num_tokens: int          # tokens this chunk contributes per attention layer
    nbytes: int              # K+V bytes across all layers
    pose: Any = None         # camera pose when generated, if known (for view-overlap policies)
    is_sink: bool = False    # initial/conditioning frames the model always keeps
    extra: dict = field(default_factory=dict)


@dataclass
class StepOutput:
    frames: Any                              # decoded frames for this chunk, (T, H, W, C) uint8
    num_frames: int
    extra: dict = field(default_factory=dict)
    # Chunks this step attended to, for adapters that choose their context inside step()
    # (HY-World's retrieval). None: the chunks cached_chunks() reported before the step.
    ctx: list[ChunkMeta] | None = None


class ModelAdapter(ABC):
    """Wraps one upstream world model behind a chunk-by-chunk interface."""

    name: str = "base"
    # True for adapters that choose each chunk's context inside step() (HY-World's retrieval):
    # the runner then gives external policies to set_context_policy() instead of calling apply_policy().
    context_in_step: bool = False

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def load(self) -> None:
        """Load weights onto the GPU. Called once per process."""

    @abstractmethod
    def reset(self, workload: Workload, seed: int) -> None:
        """Start a new session: set conditioning image/prompt, clear the cache, seed RNGs."""

    @abstractmethod
    def step(self, actions: dict, timer: ChunkTimer) -> StepOutput:
        """Generate one chunk for `actions` (canonical format, see workloads/schema.py).

        Wrap internal phases with `timer.phase(name)` using names from `phases()`.
        """

    @abstractmethod
    def cached_chunks(self) -> list[ChunkMeta]:
        """Chunks currently held in the KV cache, oldest first."""

    def apply_policy(self, keep: list[int]) -> None:
        """Physically evict every cached chunk whose idx is not in `keep`.

        Must free/shrink the K/V tensors (masking alone does not reduce memory)
        and must preserve each kept chunk's original positional index.
        Models with built-in memory management (HY-World) may leave this a no-op.
        """
        raise NotImplementedError(f"{self.name} does not support external cache policies")

    def enable_offload(self) -> None:
        """(RQ3 re-admission) For the rest of this session, `apply_policy` copies each evicted chunk's K/V
        to host memory instead of only freeing it, and restores offloaded chunks named in `keep` (at their
        original positions, in session order). The GPU cache stays the size of `keep`. Called by the
        runner after reset() for policies with `readmit`."""
        raise NotImplementedError(f"{self.name} cannot offload evicted chunks to host memory")

    def offloaded_chunks(self) -> list[ChunkMeta]:
        """Chunks held in host memory and not in the GPU cache, oldest first (empty without offload)."""
        return []

    def host_kv_bytes(self) -> int:
        """Bytes of K/V currently held in host memory (offloaded copies)."""
        return 0

    def set_context_policy(self, policy) -> None:
        """(`context_in_step` adapters) From the next step() on, filter each chunk's own context
        choice with `policy.select(candidates, chunk_idx)`; None = the model's native context.
        Called by the runner after reset(), for every session."""
        raise NotImplementedError(f"{self.name} does not choose its context in step()")

    @abstractmethod
    def kv_cache_bytes(self) -> int:
        """Bytes currently allocated for K/V (allocated capacity, not just used)."""

    def attention_modules(self) -> list:
        """Attention modules (or callables) for `attn_hooks` to wrap."""
        return []

    def attention_key_layout(self) -> list[tuple[int, int, int]]:
        """(RQ3 attention mass) The key axis of the attention call in flight, as contiguous
        `(label, start, end)` token spans covering it: label = session chunk idx (the chunk being
        generated included) or a negative label for non-chunk keys (`attn_mass.KEY_TEXT`).
        Called by `attn_hooks` right after each kernel call inside step(); the same for every layer."""
        raise NotImplementedError(f"{self.name} does not expose its attention key layout")

    @property
    def has_key_layout(self) -> bool:
        return type(self).attention_key_layout is not ModelAdapter.attention_key_layout

    def phases(self) -> list[str]:
        """Names of the timed phases inside `step`."""
        return ["denoise", "cache_update", "vae_decode"]

    def close(self) -> None:
        pass
