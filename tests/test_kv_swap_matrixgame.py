"""Matrix-Game re-admission (RQ3 phase B stage 2): offloading evicted chunks to host memory and
restoring them must leave the GPU cache byte-identical to never having evicted them, in session order.

GPU only, inside wm-matrixgame (skipped elsewhere; importing the adapter pulls in upstream):
    sbatch --export=ALL,ENV=wm-matrixgame scripts/slurm/gpu_cmd.sbatch pytest -q tests/test_kv_swap_matrixgame.py
"""

import pytest

pytest.importorskip("omegaconf")   # only in wm-matrixgame
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def mg():
    from wmh.adapters import matrixgame

    return matrixgame


def _fill(mg, n_chunks, pool_slots):
    # Shaped like the real streams: self-attn (batch 1), mouse (batch = spatial tokens), keyboard.
    streams = [mg._Stream(1, 2, 8, 6), mg._Stream(5, 2, 4, 3), mg._Stream(1, 2, 4, 3)]
    cache = mg._KVCache(streams, torch.bfloat16, torch.device("cuda"))
    pool = mg._HostPool(cache.chunk_bytes)
    pool.ensure(pool_slots)
    cache.pool = pool
    g = torch.Generator(device="cuda").manual_seed(0)
    data = {}
    for c in range(n_chunks):
        cache.reserve()
        data[c] = []
        for s in streams:
            n = s.per_chunk
            kv = [torch.randn(s.batch, n, *s.tail, generator=g, device="cuda").bfloat16() for _ in range(2)]
            s.k[:, s.used:s.used + n], s.v[:, s.used:s.used + n] = kv
            data[c].append(kv)
        cache.commit(c)
    return cache, pool, data


def _check(cache, data, keep):
    assert cache.chunks == sorted(keep)
    for p, idx in enumerate(cache.chunks):
        for s, (k, v) in zip(cache.streams, data[idx]):
            n = s.per_chunk
            assert s.used == len(cache.chunks) * n
            assert torch.equal(s.k[:, p * n:(p + 1) * n], k) and torch.equal(s.v[:, p * n:(p + 1) * n], v)


def test_offload_and_restore_round_trip(mg):
    cache, pool, data = _fill(mg, n_chunks=8, pool_slots=8)
    try:
        cap = [s.k.shape[1] for s in cache.streams]
        for keep in ({0, 5, 6, 7}, {0, 2, 6, 7}, {1, 3, 7}, {0, 1, 2, 3}, {4, 5}, set(range(8))):
            cache.evict(keep)
            cache.restore(keep)
            _check(cache, data, keep)
            assert sorted(cache.offloaded()) == sorted(set(range(8)) - keep)
        # every chunk copied to the host once (K/V of a committed chunk never changes)
        assert len(cache.host) == 8 and len(pool.free) == 0
        # restoring up to the size it already had never grows the buffers
        assert [s.k.shape[1] for s in cache.streams] == cap
        with pytest.raises(KeyError):
            cache.restore({0, 99})
    finally:
        pool.close()


def test_host_pool_is_page_locked_and_exact(mg):
    pool = mg._HostPool(3 * 2**20 + 123)
    try:
        pool.ensure(2)
        assert pool.nbytes == 2 * (3 * 2**20 + 123)   # no power-of-two rounding
        assert all(t.is_pinned() for t in pool.slots)
        pool.ensure(2)
        assert len(pool.slots) == 2
        a, b = pool.take(), pool.take()
        with pytest.raises(RuntimeError):
            pool.take()
        pool.release_all()
        assert sorted(pool.free) == [a, b] or sorted(pool.free) == [0, 1]
    finally:
        pool.close()
