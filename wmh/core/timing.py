"""CUDA-event timing for one chunk and its phases.

Events are recorded asynchronously and only synchronized once at the end of
each chunk, so timing does not insert extra syncs into the model's forward.
"""

from __future__ import annotations

from contextlib import contextmanager


class ChunkTimer:
    def __init__(self, phases: list[str], enabled_phases: bool = True):
        self.phases = phases
        self.enabled_phases = enabled_phases  # False in `clean` mode: only whole-chunk time

    @contextmanager
    def chunk(self):
        """Time one whole chunk (policy apply + step)."""
        # TODO: record start/end torch.cuda.Event(enable_timing=True)
        raise NotImplementedError
        yield

    @contextmanager
    def phase(self, name: str):
        """Time a named phase inside `adapter.step`. No-op if phases are disabled."""
        # TODO: record events per phase; accumulate if a phase is entered multiple times
        raise NotImplementedError
        yield

    def results(self) -> tuple[float, dict[str, float]]:
        """Synchronize and return (chunk_ms, {phase: ms}). Resets for the next chunk."""
        # TODO
        raise NotImplementedError
