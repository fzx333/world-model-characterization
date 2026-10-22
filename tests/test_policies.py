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
