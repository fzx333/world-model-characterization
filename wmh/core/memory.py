"""GPU memory measurement helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemSnapshot:
    alloc_bytes: int
    reserved_bytes: int
    peak_bytes: int


def reset_peak() -> None:
    """Reset peak-memory stats so the next snapshot reports the peak of one chunk."""
    # TODO: torch.cuda.reset_peak_memory_stats()
    raise NotImplementedError


def snapshot() -> MemSnapshot:
    # TODO: torch.cuda.memory_allocated / memory_reserved / max_memory_allocated
    raise NotImplementedError


def tensor_bytes(tensors) -> int:
    """Total bytes of an iterable of tensors (for adapters computing kv_cache_bytes)."""
    return sum(t.numel() * t.element_size() for t in tensors)
