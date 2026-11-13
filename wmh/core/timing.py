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
        self.current_phase: str | None = None  # read by attn_hooks to split attention time

    def event(self):
        """Record a CUDA event now (or return wall-clock time without CUDA)."""
        if not self._cuda:
            return time.perf_counter()
        import torch

        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def elapsed_ms(self, start, end) -> float:
        """Milliseconds between two `event()`s; CUDA events must be synchronized first."""
        return start.elapsed_time(end) if self._cuda else (end - start) * 1000.0

    @contextmanager
    def chunk(self):
        """Time one whole chunk (policy apply + step)."""
        start = self.event()
        try:
            yield
        finally:
            self._chunk = (start, self.event())

    @contextmanager
    def phase(self, name: str, always: bool = False):
        """Time a named phase inside `adapter.step`. No-op if phases are disabled, unless `always`
        (two events, no extra sync; for phases clean runs report too, e.g. the runner's `kv_swap`).

        A phase entered several times within one chunk is accumulated.
        """
        if not (self.enabled_phases or always):
            yield
            return
        prev, self.current_phase = self.current_phase, name
        start = self.event()
        try:
            yield
        finally:
            self._phase_events.setdefault(name, []).append((start, self.event()))
            self.current_phase = prev

    def results(self) -> tuple[float, dict[str, float]]:
        """Synchronize and return (chunk_ms, {phase: ms}). Resets for the next chunk."""
        assert self._chunk is not None, "results() called before a timed chunk"
        start, end = self._chunk
        if self._cuda:
            end.synchronize()   # phase events precede the chunk's end event on the stream
        chunk_ms = self.elapsed_ms(start, end)
        phase_ms = {name: sum(self.elapsed_ms(s, e) for s, e in evs)
                    for name, evs in self._phase_events.items()}
        self._chunk = None
        self._phase_events = {}
        return chunk_ms, phase_ms
