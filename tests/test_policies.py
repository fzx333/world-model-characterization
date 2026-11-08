import pytest

from wmh.core.adapter import ChunkMeta
from wmh.policies import build_policy


def _cache(n, sinks=0):
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100, is_sink=i < sinks) for i in range(n)]


def test_full_keeps_everything():
    assert build_policy({"name": "full"}).select(_cache(5), 5) == [0, 1, 2, 3, 4]


def test_native_is_not_external():
    assert build_policy({"name": "native"}).external is False


def test_sink_window():
    p = build_policy({"name": "sink_window", "sink": 1, "window": 3})
    assert p.select(_cache(10), 10) == [0, 7, 8, 9]


def test_sink_window_keeps_flagged_sinks():
    p = build_policy({"name": "sink_window", "sink": 0, "window": 2})
    assert p.select(_cache(6, sinks=1), 6) == [0, 4, 5]


def test_sink_window_short_history():
    p = build_policy({"name": "sink_window", "sink": 1, "window": 8})
    assert p.select(_cache(3), 3) == [0, 1, 2]


def _hy_ctx(*roles):
    """HY-World-style candidates: chunk i plays roles[i] (a tuple of source names)."""
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100, extra={"sources": list(r)}) for i, r in enumerate(roles)]


def test_ctx_sources_factorial():
    # chunk 0 (sink), a retrieved chunk, the 3 recent ones: native at step >= 6
    ctx = _hy_ctx(("sink",), ("retrieved",), ("recent",), ("recent",), ("recent",))
    sel = lambda **kw: build_policy({"name": "ctx_sources", **kw}).select(ctx, 9)
    assert sel() == [0, 1, 2, 3, 4]                                   # all on = native
    assert sel(retrieved=0) == [0, 2, 3, 4]
    assert sel(sink=0) == [1, 2, 3, 4]
    assert sel(recent=0) == [0, 1]
    assert sel(sink=0, recent=0) == [1]
    assert sel(sink=0, retrieved=0) == [2, 3, 4]
    assert sel(recent=0, retrieved=0) == [0]
    assert sel(sink=0, recent=0, retrieved=0) == []


def test_ctx_sources_keeps_chunk0_while_recent():
    ctx = _hy_ctx(("sink", "recent"), ("recent",))                 # step 2: chunk 0 is still recent
    assert build_policy({"name": "ctx_sources", "sink": 0}).select(ctx, 2) == [0, 1]
    assert build_policy({"name": "ctx_sources", "recent": 0}).select(ctx, 2) == [0]


def test_ctx_sources_needs_tagged_chunks():
    with pytest.raises(ValueError):
        build_policy({"name": "ctx_sources"}).select(_cache(3), 3)


def test_ctx_sources_grid():
    from wmh.config import expand_sweep, policy_tag, resolve

    grid = expand_sweep(resolve("policies", {"name": "ctx_sources", "sink": [0, 1], "recent": [0, 1],
                                             "retrieved": [0, 1]}))
    assert len(grid) == 8
    assert policy_tag(grid[-1]) == "ctx_sources-recent1-retrieved1-sink1"
