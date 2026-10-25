"""Wraps a model's attention modules for timing and (RQ3) attention-mass capture.

Only active in `instrumented` mode. Wrapping may break torch.compile / CUDA
graphs in upstream code; adapters should disable those when instrumented.

What gets timed: if a module has a `_wmh_attention` attribute (the bare attention
kernel call, set up by the adapter), only that is wrapped, so `t_attn_ms` excludes
QKV/O projections, RoPE and KV-cache writes. Otherwise the module's whole
`forward` is wrapped. Events go through the chunk's `ChunkTimer`, so they are
only read after its one per-chunk sync, and each call is attributed to the phase
(`timer.current_phase`) it ran in.
"""

from __future__ import annotations

import functools

from wmh.core.timing import ChunkTimer

KERNEL_ATTR = "_wmh_attention"
NO_PHASE = "other"


class AttentionHooks:
    def __init__(self, modules: list, timer: ChunkTimer, time_attention: bool = True,
                 capture_mass: bool = False):
        if capture_mass:   # fail before generating anything, not after the first chunk
            raise NotImplementedError("attention-mass capture (RQ3) is not implemented yet")
        self.modules = modules
        self.timer = timer
        self.time_attention = time_attention
        self.capture_mass = capture_mass
        self._originals: list[tuple[object, str, object]] = []   # (module, attr, original)
        self._events: list[tuple[str, object, object]] = []      # (phase, start, end)

    def install(self) -> None:
        assert not self._originals, "hooks already installed"
        if not self.time_attention:
            return
        for m in self.modules:
            attr = KERNEL_ATTR if hasattr(m, KERNEL_ATTR) else "forward"
            # Saved as found: `None` means a class-level method (restored by deleting the override).
            self._originals.append((m, attr, m.__dict__.get(attr)))
            setattr(m, attr, self._timed(getattr(m, attr)))

    def _timed(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            phase = self.timer.current_phase or NO_PHASE
            start = self.timer.event()
            try:
                return fn(*args, **kwargs)
            finally:
                self._events.append((phase, start, self.timer.event()))
        return wrapper

    def remove(self) -> None:
        for m, attr, orig in reversed(self._originals):
            if orig is None:
                delattr(m, attr)
            else:
                setattr(m, attr, orig)
        self._originals = []

    def attn_ms_by_phase(self) -> dict[str, float]:
        """Attention time per phase for the last chunk (call after ChunkTimer.results syncs)."""
        out: dict[str, float] = {}
        for phase, s, e in self._events:
            out[phase] = out.get(phase, 0.0) + self.timer.elapsed_ms(s, e)
        return out

    def attn_ms(self) -> float:
        """Total attention time for the last chunk (call after ChunkTimer.results syncs)."""
        return sum(self.attn_ms_by_phase().values())

    def attention_mass_by_chunk(self) -> dict[int, float]:
        """RQ3: fraction of query attention mass landing on each cached chunk idx.

        Needs the softmax weights, which fused kernels do not expose; likely
        computed on a sampled subset of heads/queries with an explicit softmax.
        Also needs the cached-chunk -> token-range layout from the adapter.
        """
        # TODO (RQ3)
        raise NotImplementedError

    def reset(self) -> None:
        """Clear per-chunk accumulators."""
        self._events = []
