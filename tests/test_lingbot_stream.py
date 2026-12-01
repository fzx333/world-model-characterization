"""LingBot's host-streamed K/V cache (RQ3 stage 22, `host_kv`): what each layer attends to must be byte-identical to the
all-GPU cache's, chunk by chunk, and the attention kernel must be right at the 61-chunk key length (the `full` runs the
gate compares with stop at 37 past chunks; from 46 past chunks one layer's keys exceed 2^31 bytes).

GPU only, inside wm-lingbot-b200 (skipped elsewhere; importing the adapter pulls in upstream):
    sbatch --export=ALL,ENV=wm-lingbot-b200 scripts/slurm/gpu_cmd.sbatch pytest -q tests/test_lingbot_stream.py
"""

import pytest

pytest.importorskip("easydict")   # upstream's config; only in the LingBot env
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

LAYERS, NTOK, HEADS, DIM, CHUNKS = 3, 6, 2, 4, 61


@pytest.fixture(scope="module")
def lb():
    from wmh.adapters import lingbot

    return lingbot


@pytest.fixture
def pool(lb):
    p = lb._HostPool((LAYERS, 2, NTOK, HEADS, DIM), torch.bfloat16)
    yield p
    torch.cuda.synchronize()
    p.close()


def _caches(lb, pool, gpu_chunks):
    args = (LAYERS, HEADS, DIM, torch.bfloat16, torch.device("cuda"))
    return lb._KVCache(*args), lb._StreamedKVCache(*args, gpu_chunks, pool)


def _step(caches, idx, g, forwards=5):
    """One chunk as the adapter drives it: several forwards over the layers, each overwriting the in-flight chunk."""
    for c in caches:
        c.reserve(NTOK)
    for _ in range(forwards):
        for layers in zip(*(c.layers for c in caches)):
            kv = [torch.randn(1, NTOK, HEADS, DIM, generator=g, device="cuda").bfloat16() for _ in range(2)]
            for a, b in zip(*(layer.write(*kv) for layer in layers)):
                assert a.shape == b.shape and torch.equal(a, b)
                # What the kernel gets: upstream flattens the size-1 batch dim, whose stride is the buffers' capacity (they differ).
                a, b = a.flatten(0, 1), b.flatten(0, 1)
                assert a.is_contiguous() and b.is_contiguous() and a.stride() == b.stride()
    for c in caches:
        c.commit(idx)


@pytest.mark.parametrize("gpu_chunks", [1, 4, 28, 60, 100])
def test_streamed_context_equals_gpu_context(lb, pool, gpu_chunks):
    g = torch.Generator(device="cuda").manual_seed(0)
    full, streamed = _caches(lb, pool, gpu_chunks)
    for c in range(CHUNKS):
        _step((full, streamed), c, g)
        assert [(x.idx, x.start, x.ntok) for x in full.chunks] == [(x.idx, x.start, x.ntok) for x in streamed.chunks]
        assert full.used() == streamed.used()
    assert len(streamed.host) == max(0, CHUNKS - gpu_chunks)
    assert streamed.layers[0].k.shape[1] == min(gpu_chunks, CHUNKS) * NTOK     # the GPU buffer stopped growing


def test_pool_is_reused_by_the_next_session(lb, pool):
    g = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(2):
        caches = _caches(lb, pool, 2)
        for c in range(8):
            _step(caches, c, g, forwards=2)
        assert len(pool.slots) == 6


@pytest.mark.parametrize("gpu_chunks", [2, 100])
def test_a_dropped_cache_frees_its_gpu_memory_at_once(lb, pool, gpu_chunks):
    """`_release()` only drops the reference: K/V must go with it, without waiting for Python's cyclic GC."""
    import gc

    g = torch.Generator(device="cuda").manual_seed(3)
    gc.collect()
    gc.disable()
    try:
        before = torch.cuda.memory_allocated()
        _, cache = _caches(lb, pool, gpu_chunks)
        for c in range(8):
            cache.reserve(NTOK)
            for layer in cache.layers:
                layer.write(*(torch.randn(1, NTOK, HEADS, DIM, generator=g, device="cuda").bfloat16() for _ in range(2)))
            cache.commit(c)
        assert torch.cuda.memory_allocated() > before
        torch.cuda.synchronize()
        del cache, layer
        assert torch.cuda.memory_allocated() == before
    finally:
        gc.enable()


def test_evicting(lb, pool):
    """A policy whose budget fits on the GPU evicts as ever; evicting streamed chunks is refused."""
    g = torch.Generator(device="cuda").manual_seed(2)
    full, streamed = _caches(lb, pool, 4)
    for c in range(12):
        keep = {x.idx for x in full.chunks if x.idx == 0 or x.idx > c - 3}
        for x in (full, streamed):
            x.evict(keep)
        _step((full, streamed), c, g, forwards=2)
    assert not streamed.host
    for c in range(12, 15):
        _step((full, streamed), c, g, forwards=2)
    assert streamed.host
    streamed.evict({x.idx for x in streamed.chunks})    # `full` keeps everything: fine
    with pytest.raises(NotImplementedError):
        streamed.evict({0})


def test_kernel_at_61_chunks(lb):
    """Keys of one layer at LingBot's real shape, 38 to 61 chunks: a query aligned with a single far key must return that
    key's value wherever it sits (an index overflow would not), and a random context must match the explicit softmax."""
    ntok, heads, dim = 4524, 40, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    for chunks in (38, 46, 47, 61):
        n = chunks * ntok
        k = torch.randn(1, n, heads, dim, generator=g, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, n, heads, dim, generator=g, device="cuda", dtype=torch.bfloat16)
        at = torch.tensor([0, 1, n // 3, n // 2, 209_714 % n, 209_715 % n, n - ntok, n - 2, n - 1], device="cuda")
        k[:, at] = 0
        for j, pos in enumerate(at):
            k[:, pos, :, j] = 60.0                              # needle j: its own axis
        q = torch.zeros(1, len(at), heads, dim, device="cuda", dtype=torch.bfloat16)
        for j in range(len(at)):
            q[:, j, :, j] = 60.0                                # score 60 * 60 / sqrt(128) = 318 vs |randn| * 5
        assert torch.equal(lb.attention(q, k, v), v[:, at])
        k[:, at] = torch.randn(1, len(at), heads, dim, generator=g, device="cuda", dtype=torch.bfloat16)
        # x4: scores of sd 4, so a few keys carry the mass and the outputs are far from 0 (with sd 1 they'd be ~0.004)
        q = 4 * torch.randn(1, 64, heads, dim, generator=g, device="cuda", dtype=torch.bfloat16)
        got = lb.attention(q, k, v)[0].float()
        assert got.abs().mean() > 0.1
        for h in (0, 39):
            p = torch.softmax(q[0, :, h].float() @ k[0, :, h].float().T / dim ** 0.5, dim=-1)
            assert torch.allclose(got[:, h], p @ v[0, :, h].float(), atol=0.02)
        del k, v
