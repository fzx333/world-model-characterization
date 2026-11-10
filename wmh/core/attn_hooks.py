"""Wraps a model's attention modules for timing and (RQ3) attention-mass capture.

Only active in `instrumented` mode. Wrapping may break torch.compile / CUDA
graphs in upstream code; adapters should disable those when instrumented.

What gets timed: if a module has a `_wmh_attention` attribute (the bare attention
kernel call, set up by the adapter), only that is wrapped, so `t_attn_ms` excludes
QKV/O projections, RoPE and KV-cache writes. Otherwise the module's whole
`forward` is wrapped. Events go through the chunk's `ChunkTimer`, so they are
only read after its one per-chunk sync, and each call is attributed to the phase
(`timer.current_phase`) it ran in.

Attention mass (`capture_mass`, RQ3): after each kernel call, outside its timing events,
`attn_mass.MassSampler` recomputes the softmax for sampled heads/queries and sums it over the
key-axis spans from `key_layout()` (the adapter's `attention_key_layout`). Needs the bare kernel
call (`_wmh_attention`, whose args are `(q, k, v)`). The extra work is inside the chunk's
timed region, so chunk time and attention share from mass-capture runs are not comparable.
"""

from __future__ import annotations

import functools
from typing import Callable

from wmh.core.attn_mass import QK_LAYOUT_ATTR, MassSampler, Span
from wmh.core.timing import ChunkTimer

KERNEL_ATTR = "_wmh_attention"
NO_PHASE = "other"


class AttentionHooks:
    def __init__(self, modules: list, timer: ChunkTimer, time_attention: bool = True,
                 capture_mass: bool = False, key_layout: Callable[[], list[Span]] | None = None,
                 mass_options: dict | None = None):
        if capture_mass:   # fail before generating anything, not after the first chunk
            if key_layout is None:
                raise NotImplementedError("attention-mass capture needs the adapter's attention_key_layout()")
            missing = [i for i, m in enumerate(modules) if not hasattr(m, KERNEL_ATTR)]
            if missing:
                raise NotImplementedError(f"attention-mass capture needs `{KERNEL_ATTR}` on every module "
                                          f"(missing on {missing[:5]})")
        self.modules = modules
        self.timer = timer
        self.time_attention = time_attention
        self.capture_mass = capture_mass
        self.key_layout = key_layout
        self.mass = MassSampler(**(mass_options or {})) if capture_mass else None
        self._originals: list[tuple[object, str, object]] = []   # (module, attr, original)
        self._events: list[tuple[str, object, object]] = []      # (phase, start, end)

    def install(self) -> None:
        assert not self._originals, "hooks already installed"
        if not (self.time_attention or self.capture_mass):
            return
        for i, m in enumerate(self.modules):
            attr = KERNEL_ATTR if hasattr(m, KERNEL_ATTR) else "forward"
            # Saved as found: `None` means a class-level method (restored by deleting the override).
            self._originals.append((m, attr, m.__dict__.get(attr)))
            setattr(m, attr, self._wrap(getattr(m, attr), i, getattr(m, QK_LAYOUT_ATTR, "bshd")))

    def _wrap(self, fn, layer: int, qk_layout: str):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            phase = self.timer.current_phase or NO_PHASE
            start = self.timer.event() if self.time_attention else None
            try:
                out = fn(*args, **kwargs)
            finally:
                if self.time_attention:
                    self._events.append((phase, start, self.timer.event()))
            if self.capture_mass:
                self.mass.capture(layer, phase, args, kwargs, out, self.key_layout(), qk_layout)
            return out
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

    def attention_mass_by_chunk(self) -> dict:
        """RQ3: where the last chunk's attention mass went, per phase (call after the chunk's sync).

        `{"mean": {phase: {label: mass}}, "by_layer": {phase: {label: [mass per layer]}},
        "calls": {phase: n}}` (+ `"verify_err"`), labels = key-span labels from the adapter's
        `attention_key_layout` (session chunk idx, the chunk being generated included; negative
        for non-chunk keys). Each layer's masses sum to 1; see `attn_mass.MassSampler.results`.
        """
        return self.mass.results() if self.mass else {}

    def reset(self) -> None:
        """Clear per-chunk accumulators."""
        self._events = []
        if self.mass:
            self.mass.reset()
