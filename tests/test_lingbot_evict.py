"""LingBot's chunk eviction for arbitrary kept sets (RQ3 stage 20: `coverage` keeps a scattered set; every earlier
LingBot run evicted the oldest non-sink chunk, i.e. one contiguous block): the kept chunks' K/V must be byte-identical
afterwards, in session order, and stay so over repeated evict / grow cycles.

GPU only, inside wm-lingbot-b200 (skipped elsewhere; importing the adapter pulls in upstream):
    sbatch --export=ALL,ENV=wm-lingbot-b200 scripts/slurm/gpu_cmd.sbatch pytest -q tests/test_lingbot_evict.py
"""

import pytest

pytest.importorskip("easydict")   # upstream's config; only in the LingBot env
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

NTOK, HEADS, DIM = 6, 2, 4


@pytest.fixture
def lb():
    from wmh.adapters import lingbot

    return lingbot


def _append(cache, data, idx, g):
    cache.reserve(NTOK)
    data[idx] = []
    for layer in cache.layers:
        kv = [torch.randn(1, NTOK, HEADS, DIM, generator=g, device="cuda").bfloat16() for _ in range(2)]
        layer.write(*kv)
        data[idx].append(kv)
    cache.commit(idx)


def _check(cache, data, keep):
    assert [c.idx for c in cache.chunks] == sorted(keep)
    for layer, l in zip(cache.layers, range(len(cache.layers))):
        assert layer.used == len(keep) * NTOK
        for c in cache.chunks:
            k, v = data[c.idx][l]
            assert torch.equal(layer.k[:, c.start:c.start + NTOK], k) and torch.equal(layer.v[:, c.start:c.start + NTOK], v)


def test_coverage_kept_sets_survive_evict_and_grow(lb):
    """The real kept sets of the LingBot arms at 17 (stages 20-23), 9 (stage 24) and 33 (stages 25-26), chunk by chunk, as the runner
    applies them."""
    from types import SimpleNamespace

    from wmh.policies import build_policy

    def split(budget, w):
        return {"name": "coverage", "sink": 1, "window": w, "k": budget - 1 - w, "spread": "gap", "per_scene": True}

    cfgs = [(17, split(17, w)) for w in (2, 4, 8, 12)] + [(17, {"name": "sink_window", "sink": 1, "window": 16})]
    cfgs += [(9, split(9, w)) for w in (2, 4, 6)] + [(9, {"name": "sink_window", "sink": 1, "window": 8})]
    cfgs += [(33, split(33, w)) for w in (2, 16, 28)] + [(33, {"name": "sink_window", "sink": 1, "window": 32})]
    cfgs += [(33, {"name": "coverage", "sink": 1, "window": 2, "k": 30, "spread": "gap"})]       # stage 26: ties drop the oldest
    for budget, cfg in cfgs:
        g = torch.Generator(device="cuda").manual_seed(0)
        policy = build_policy(cfg)
        policy.reset(SimpleNamespace(name="rq2_loop_5", poses=None), seed=1)
        cache, data = lb._KVCache(3, HEADS, DIM, torch.bfloat16, torch.device("cuda")), {}
        for c in range(61):
            keep = policy.select([lb.ChunkMeta(idx=x.idx, num_tokens=NTOK, nbytes=1) for x in cache.chunks], c)
            cache.evict(set(keep))
            _check(cache, data, keep)
            _append(cache, data, c, g)
        assert len(cache.chunks) == budget + 1    # the budget + the last chunk


def test_random_kept_sets(lb):
    import random

    rnd = random.Random(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(20):
        cache, data = lb._KVCache(2, HEADS, DIM, torch.bfloat16, torch.device("cuda")), {}
        for c in range(12):
            _append(cache, data, c, g)
        keep = set(rnd.sample(range(12), rnd.randint(1, 12)))
        cache.evict(keep)
        _check(cache, data, keep)
