"""GPU memory measurement helpers.

torch is imported lazily so `wmh` stays importable without it; without CUDA
every snapshot is zero.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemSnapshot:
    alloc_bytes: int
    reserved_bytes: int
    peak_bytes: int


def _cuda():
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda if torch.cuda.is_available() else None


def reset_peak() -> None:
    """Reset peak-memory stats so the next snapshot reports the peak of one chunk."""
    cuda = _cuda()
    if cuda is not None:
        cuda.reset_peak_memory_stats()


def snapshot() -> MemSnapshot:
    cuda = _cuda()
    if cuda is None:
        return MemSnapshot(0, 0, 0)
    return MemSnapshot(
        alloc_bytes=cuda.memory_allocated(),
        reserved_bytes=cuda.memory_reserved(),
        peak_bytes=cuda.max_memory_allocated(),
    )


def is_oom(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory error (the runner records these instead of crashing)."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    # Some extensions and older code paths raise a plain RuntimeError instead.
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc)


def free_cached() -> None:
    """Drop garbage and return cached blocks to the driver, e.g. after an OOM."""
    import gc

    gc.collect()
    cuda = _cuda()
    if cuda is not None:
        cuda.empty_cache()


def tensor_bytes(tensors) -> int:
    """Total bytes of an iterable of tensors (for adapters computing kv_cache_bytes)."""
    return sum(t.numel() * t.element_size() for t in tensors)


def host_rss_bytes() -> int:
    """Resident set size of this process (Linux /proc; 0 elsewhere). Includes pinned/registered host
    memory, e.g. offloaded K/V."""
    try:
        import os

        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0
