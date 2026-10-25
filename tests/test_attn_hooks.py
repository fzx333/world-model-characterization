import time

import pytest

from wmh.core.attn_hooks import AttentionHooks
from wmh.core.timing import ChunkTimer


def _kernel(x):
    time.sleep(0.002)
    return x


class KernelModule:
    """Like the LingBot self-attention: `forward` does other work around `_wmh_attention`."""

    def __init__(self):
        self._wmh_attention = _kernel

    def forward(self, x):
        time.sleep(0.01)   # projections etc.: must not be counted
        return self._wmh_attention(x)


class PlainModule:
    def forward(self, x):
        time.sleep(0.002)
        return x


def _chunk(timer, modules, phases=("denoise", "denoise", "cache_update")):
    with timer.chunk():
        for p in phases:
            with timer.phase(p):
                for m in modules:
                    m.forward(1)
        for m in modules:   # outside any phase
            m.forward(1)
    return timer.results()


def test_times_kernel_only_and_splits_by_phase():
    mods = [KernelModule(), KernelModule()]
    timer = ChunkTimer(["denoise", "cache_update"])
    hooks = AttentionHooks(mods, timer)
    hooks.install()
    hooks.reset()
    chunk_ms, _ = _chunk(timer, mods)
    by_phase = hooks.attn_ms_by_phase()
    assert set(by_phase) == {"denoise", "cache_update", "other"}
    assert by_phase["denoise"] >= 2 * 2 * 2   # 2 phases x 2 modules x 2 ms
    # 8 kernel calls of ~2 ms; whole forwards would add 80 ms more
    assert 16 <= hooks.attn_ms() < 16 + 40 < chunk_ms
    assert hooks.attn_ms() == pytest.approx(sum(by_phase.values()))

    hooks.reset()
    assert hooks.attn_ms() == 0.0 and hooks.attn_ms_by_phase() == {}


def test_falls_back_to_forward_and_remove_restores():
    kernel_mod, plain_mod = KernelModule(), PlainModule()
    timer = ChunkTimer(["denoise"])
    hooks = AttentionHooks([kernel_mod, plain_mod], timer)
    hooks.install()
    assert "forward" in plain_mod.__dict__ and kernel_mod._wmh_attention is not _kernel
    _chunk(timer, [plain_mod], phases=("denoise",))
    assert hooks.attn_ms_by_phase()["denoise"] >= 2

    hooks.remove()
    assert "forward" not in plain_mod.__dict__   # class method visible again
    assert kernel_mod._wmh_attention is _kernel
    hooks.reset()
    _chunk(timer, [plain_mod, kernel_mod], phases=("denoise",))
    assert hooks.attn_ms() == 0.0


def test_mass_capture_fails_fast():
    with pytest.raises(NotImplementedError):
        AttentionHooks([], ChunkTimer([]), capture_mass=True)
