"""CUDA-event timing for one chunk and its phases.

Events are recorded asynchronously and only synchronized once at the end of
each chunk, so timing does not insert extra syncs into the model's forward.
Without CUDA (plumbing tests on the login node) it falls back to wall-clock time.
"""

from __future__ import annotations

import time
from contextlib import contextmanager


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class ChunkTimer:
    def __init__(self, phases: list[str], enabled_phases: bool = True):
        self.phases = phases
        self.enabled_phases = enabled_phases  # False in `clean` mode: only whole-chunk time
        self._cuda = _cuda_available()
        self._chunk = None                    # (start, end) events of the current chunk
        self._phase_events: dict[str, list[tuple]] = {}

    def _event(self):
        if not self._cuda:
            return time.perf_counter()
        import torch

        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _elapsed_ms(self, start, end) -> float:
        return start.elapsed_time(end) if self._cuda else (end - start) * 1000.0

    @contextmanager
    def chunk(self):
        """Time one whole chunk (policy apply + step)."""
        start = self._event()
        try:
            yield
        finally:
            self._chunk = (start, self._event())

    @contextmanager
    def phase(self, name: str):
        """Time a named phase inside `adapter.step`. No-op if phases are disabled.

        A phase entered several times within one chunk is accumulated.
        """
        if not self.enabled_phases:
            yield
            return
        start = self._event()
        try:
            yield
        finally:
            self._phase_events.setdefault(name, []).append((start, self._event()))

    def results(self) -> tuple[float, dict[str, float]]:
        """Synchronize and return (chunk_ms, {phase: ms}). Resets for the next chunk."""
        assert self._chunk is not None, "results() called before a timed chunk"
        start, end = self._chunk
        if self._cuda:
            end.synchronize()   # phase events precede the chunk's end event on the stream
        chunk_ms = self._elapsed_ms(start, end)
        phase_ms = {name: sum(self._elapsed_ms(s, e) for s, e in evs)
                    for name, evs in self._phase_events.items()}
        self._chunk = None
        self._phase_events = {}
        return chunk_ms, phase_ms
