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
    with pytest.raises(NotImplementedError, match="key_layout"):
        AttentionHooks([], ChunkTimer([]), capture_mass=True)
    with pytest.raises(NotImplementedError, match="_wmh_attention"):
        AttentionHooks([PlainModule()], ChunkTimer([]), capture_mass=True, key_layout=lambda: [])


def test_merge_spans():
    from wmh.core.attn_mass import merge_spans

    assert merge_spans([0, 0, 3, 5, 5, 5], 10, start=7) == [(0, 7, 27), (3, 27, 37), (5, 37, 67)]
    assert merge_spans([], 10) == []


# ---- attention mass (needs torch, CPU is enough) ----

def _flash_like(q, k, v):
    """[B, S, H, D] in and out, like wan's flash_attention."""
    import torch.nn.functional as F
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def _exact_mass(q, k, spans):
    """Mean over all (batch, head, query) rows of the softmax summed per span; q, k [B, H, S, D]."""
    import torch
    p = torch.softmax(q.double() @ k.double().transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)
    p = p.reshape(-1, k.shape[2]).mean(0)
    return {lab: float(p[s:e].sum()) for lab, s, e in spans}


def _qkv(B=1, H=4, Lq=12, Lk=40, D=16, seed=0):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(B, L, H, D, generator=g) * 2 for L in (Lq, Lk, Lk))
    k[:, 30:] += 3 * q.mean(1, keepdim=True)   # make the last span attract mass
    return q, k, v


@pytest.mark.parametrize("layout", ["bshd", "bhsd"])
def test_mass_matches_exact_softmax_when_all_rows_sampled(layout):
    from wmh.core.attn_mass import MassSampler

    q, k, v = _qkv(B=2)
    spans = [(-1, 0, 5), (0, 5, 20), (3, 20, 30), (4, 30, 40)]
    if layout == "bshd":
        args, out = (q, k, v), _flash_like(q, k, v)
    else:
        args = tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = _flash_like(q, k, v).transpose(1, 2)
    ms = MassSampler(heads="all", queries=q.shape[1], verify=True, mem_budget=1)   # 1 byte: one head per block
    ms.capture(0, "denoise", args, {}, out, spans, layout)
    ms.capture(0, "denoise", args, {}, out, spans, layout)
    res = ms.results()
    exact = _exact_mass(q.transpose(1, 2), k.transpose(1, 2), spans)
    assert res["calls"] == {"denoise": 2}
    for lab, m in exact.items():
        assert res["mean"]["denoise"][lab] == pytest.approx(m, rel=1e-3)
        assert res["by_layer"]["denoise"][lab] == [res["mean"]["denoise"][lab]]
    assert sum(res["mean"]["denoise"].values()) == pytest.approx(1, abs=1e-3)
    assert exact[4] > 0.5
    assert res["verify_err"] < 1e-4


def test_mass_is_fp32_under_bf16_autocast():
    """The kernel call runs inside the model's bf16 autocast; the explicit softmax must not."""
    torch = pytest.importorskip("torch")
    from wmh.core.attn_mass import MassSampler

    q, k, v = _qkv(Lq=32, Lk=400, D=64)
    k[:, 300:] = k[:, 300:] * 4     # large logits, where bf16 QK^T is visibly off
    spans = [(0, 0, 100), (1, 100, 300), (2, 300, 400)]
    exact = _exact_mass(q.transpose(1, 2), k.transpose(1, 2), spans)
    out = _flash_like(q, k, v)    # fp32 reference, outside autocast
    ms = MassSampler(heads="all", queries=32, verify=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ms.capture(0, "d", (q, k, v), {}, out, spans)
        assert torch.is_autocast_enabled("cpu")    # restored for the model
    res = ms.results()
    assert res["verify_err"] < 1e-4               # bf16 QK^T / PV: ~1e-2
    for lab, m in exact.items():
        assert res["mean"]["d"][lab] == pytest.approx(m, rel=1e-3, abs=1e-6)


def test_verify_catches_wrong_scale_and_layout_errors():
    from wmh.core.attn_mass import MassSampler

    q, k, v = _qkv()
    out = _flash_like(q, k, v)
    ms = MassSampler(heads="all", queries=12, verify=True)
    ms.capture(0, "x", (q, k, v), {"softmax_scale": 1.0}, out, [(0, 0, 40)])   # kernel used 1/sqrt(D)
    assert ms.results()["verify_err"] > 0.05
    with pytest.raises(AssertionError, match="cover 30 keys"):
        ms.capture(0, "x", (q, k, v), {}, out, [(0, 0, 30)])
    with pytest.raises(AssertionError, match="causal"):
        ms.capture(0, "x", (q, k, v), {"causal": True}, out, [(0, 0, 40)])


def test_sampling_is_seeded_and_leaves_global_rng_alone():
    torch = pytest.importorskip("torch")
    from wmh.core.attn_mass import MassSampler

    q, k, v = _qkv(H=8, Lq=200)
    out = _flash_like(q, k, v)
    spans = [(0, 0, 20), (1, 20, 40)]
    torch.manual_seed(123)
    state = torch.random.get_rng_state()
    runs = []
    for _ in range(2):
        ms = MassSampler(heads=3, queries=16, seed=7)
        for _ in range(3):
            ms.capture(0, "denoise", (q, k, v), {}, out, spans)
        runs.append(ms.results()["mean"])
    assert runs[0] == runs[1]
    assert torch.equal(torch.random.get_rng_state(), state)
    exact = _exact_mass(q.transpose(1, 2), k.transpose(1, 2), spans)
    assert runs[0]["denoise"][1] == pytest.approx(exact[1], abs=0.1)   # sampled, so loosely


class FlashModule:
    def __init__(self):
        self._wmh_attention = _flash_like


def test_hooks_capture_mass_per_phase_and_layer():
    q, k, v = _qkv()
    mods = [FlashModule(), FlashModule(), FlashModule()]
    timer = ChunkTimer(["denoise", "cache_update"])
    layout = {"spans": [(0, 0, 25), (1, 25, 40)]}
    hooks = AttentionHooks(mods, timer, capture_mass=True, key_layout=lambda: layout["spans"],
                           mass_options={"heads": "all", "queries": 12})
    hooks.install()
    hooks.reset()
    with timer.chunk():
        with timer.phase("denoise"):
            for _ in range(2):
                outs = [m._wmh_attention(q, k, v) for m in mods]
        layout["spans"] = [(0, 0, 10), (1, 10, 40)]
        with timer.phase("cache_update"):
            mods[1]._wmh_attention(q, k, v)
    timer.results()
    res = hooks.attention_mass_by_chunk()
    outputs_unchanged = all(o.equal(_flash_like(q, k, v)) for o in outs)
    assert outputs_unchanged
    assert res["calls"] == {"denoise": 6, "cache_update": 1}
    den = res["by_layer"]["denoise"]
    assert len(den[0]) == 3 and den[0][0] == den[0][2]           # same q/k in every layer
    assert den[0][0] + den[1][0] == pytest.approx(1, abs=1e-3)
    assert res["by_layer"]["cache_update"][0] == [None, pytest.approx(res["mean"]["cache_update"][0])]
    assert hooks.attn_ms_by_phase().keys() == {"denoise", "cache_update"}

    hooks.reset()
    assert hooks.attention_mass_by_chunk() == {}
    hooks.remove()
    assert all(m._wmh_attention is _flash_like for m in mods)
