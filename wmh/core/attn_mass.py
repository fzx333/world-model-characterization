"""Attention mass per cached chunk (RQ3), from an explicit softmax on sampled heads and queries.

Fused kernels (flash-attn, SDPA) never materialize the softmax, so for each wrapped attention
call `MassSampler.capture` recomputes it for a subset of rows: a fixed, evenly spaced subset of
heads and a fresh random subset of queries per call (from the sampler's own seeded generator, so
the model's RNG streams are untouched and runs with the same call sequence draw the same
queries). For each row, p = softmax(q k^T * scale) is computed in fp32 over *all* keys, then
summed over each span of the key axis the adapter reports (`ModelAdapter.attention_key_layout`).
A call's mass is the mean over its sampled (batch, head, query) rows, so it sums to 1 over spans.

Span labels are session chunk indices (the chunk being generated included, i.e. age 0) or
negative labels for keys that are not a chunk (`KEY_TEXT`).

With `verify`, the sampled rows' p @ V is compared against the kernel's own output, which
checks the q/k layout, the scale and the key coverage against the real kernel.

torch is imported lazily: `wmh.core` must stay importable without it.
"""

from __future__ import annotations

from contextlib import contextmanager

KEY_TEXT = -1   # text / conditioning tokens on the key axis (HY-World's text K/V)
QK_LAYOUT_ATTR = "_wmh_qk_layout"   # on the wrapped module: "bshd" (flash-attn, default) or "bhsd" (SDPA)

Span = tuple[int, int, int]   # (label, start, end) on the key axis


def merge_spans(labels: list[int], tokens: int, start: int = 0) -> list[Span]:
    """Spans for consecutive equal-size key groups (e.g. latent frames) labelled `labels`,
    merging neighbours with the same label."""
    spans: list[list[int]] = []
    pos = start
    for lab in labels:
        if spans and spans[-1][0] == lab:
            spans[-1][2] = pos + tokens
        else:
            spans.append([lab, pos, pos + tokens])
        pos += tokens
    return [tuple(s) for s in spans]


class MassSampler:
    def __init__(self, heads: int | str = 8, queries: int = 64, seed: int = 0,
                 mem_budget: int = 512 << 20, verify: bool = False):
        self.heads = heads             # number of heads to sample, or "all"
        self.queries = queries         # queries sampled per call
        self.seed = seed
        self.mem_budget = mem_budget   # bytes of fp32 scratch per head block
        self.verify = verify
        self._gen = {}                 # device -> torch.Generator
        self._seg_cache: dict = {}     # (spans, device) -> segment-id tensor over the key axis
        self.reset()

    def reset(self) -> None:
        """Clear per-chunk accumulators."""
        self._records: list[tuple[int, str, tuple[int, ...], object]] = []   # (layer, phase, labels, mass)
        self._verify_err = []

    # ---- per call ----

    def capture(self, layer: int, phase: str, args: tuple, kwargs: dict, out, spans: list[Span],
                qk_layout: str = "bshd") -> None:
        """Accumulate the mass of one attention call `out = kernel(q, k, v, **kwargs)`.
        Nothing is synchronized; results are read after the chunk's sync."""
        with _true_fp32(args[0].device.type):
            self._capture(layer, phase, args, kwargs, out, spans, qk_layout)

    def _capture(self, layer, phase, args, kwargs, out, spans, qk_layout) -> None:
        import torch

        q, k, v = args[:3]
        scale = _scale(kwargs, q.shape[-1])
        if qk_layout == "bshd":
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))   # -> [B, H, S, D] views
            out = out.transpose(1, 2)
        else:
            assert qk_layout == "bhsd", f"unknown qk layout {qk_layout!r}"
        B, H, Lq, D = q.shape
        Lk = k.shape[2]
        _check_spans(spans, Lk)
        dev = q.device

        heads = self._head_idx(H, dev)
        nq = min(self.queries, Lq)
        qi = torch.randperm(Lq, generator=self._generator(dev), device=dev)[:nq]
        qs = q[:, heads][:, :, qi].float() * scale              # [B, h, nq, D]
        seg = self._segments(spans, dev)
        key_sum = torch.zeros(Lk, dtype=torch.float32, device=dev)

        per_head = B * Lk * (D + 2 * nq) * 4                    # fp32 K copy + scores + softmax
        hb = max(1, self.mem_budget // per_head)
        for h0 in range(0, len(heads), hb):
            hs = heads[h0:h0 + hb]
            kb = k[:, hs].float()                               # [B, hb, Lk, D]
            p = torch.softmax(qs[:, h0:h0 + hb] @ kb.transpose(-1, -2), dim=-1)   # [B, hb, nq, Lk]
            del kb
            key_sum += p.sum(dim=(0, 1, 2))
            if self.verify:
                recon = p @ v[:, hs].float()                    # [B, hb, nq, D]
                ref = out[:, hs][:, :, qi].float()
                self._verify_err.append(((recon - ref).norm() / ref.norm().clamp_min(1e-12)).reshape(1))
        mass = torch.zeros(len(spans), dtype=torch.float32, device=dev).index_add_(0, seg, key_sum)
        mass /= B * len(heads) * nq
        self._records.append((layer, phase, tuple(s[0] for s in spans), mass))

    def _head_idx(self, H: int, dev):
        import torch

        n = H if self.heads == "all" else min(int(self.heads), H)
        return torch.linspace(0, H - 1, n, device=dev).round().long().unique()

    def _generator(self, dev):
        import torch

        if dev not in self._gen:
            g = torch.Generator(device=dev)
            g.manual_seed(self.seed)
            self._gen[dev] = g
        return self._gen[dev]

    def _segments(self, spans: list[Span], dev):
        import torch

        key = (tuple(spans), str(dev))
        seg = self._seg_cache.get(key)
        if seg is None:
            if len(self._seg_cache) > 16:
                self._seg_cache.clear()
            lengths = torch.tensor([e - s for _, s, e in spans])
            seg = torch.repeat_interleave(torch.arange(len(spans)), lengths).to(dev)
            self._seg_cache[key] = seg
        return seg

    # ---- per chunk (after the chunk's sync) ----

    def results(self) -> dict:
        """{"by_layer": {phase: {label: [mass per layer]}}, "mean": {phase: {label: mass}},
        "calls": {phase: n}, "verify_err": (with `verify`) max over calls and head blocks of
        ||p @ V - kernel output|| / ||kernel output|| on the sampled rows; flash-attn rounds P to bf16
        before P @ V and returns bf16 (LingBot: 1.7e-3 vs an fp64 reference), while a wrong layout or
        scale gives >= 0.1}.

        Per layer: mean over that layer's calls in the phase (e.g. the denoising steps). A label
        absent from some of a layer's calls counts 0 there. Layers are indices into the hooked
        modules; layers that never ran in a phase are left out of its mean and get None."""
        import torch

        if not self._records:
            return {}
        flat = torch.cat([m for *_, m in self._records]).cpu().tolist()
        sums: dict[str, dict[int, dict[int, float]]] = {}   # phase -> layer -> label -> sum
        calls: dict[str, dict[int, int]] = {}                # phase -> layer -> n calls
        pos = 0
        for layer, phase, labels, _ in self._records:
            per = sums.setdefault(phase, {}).setdefault(layer, {})
            for lab, m in zip(labels, flat[pos:pos + len(labels)]):
                per[lab] = per.get(lab, 0.0) + m
            pos += len(labels)
            c = calls.setdefault(phase, {})
            c[layer] = c.get(layer, 0) + 1

        by_layer, mean = {}, {}
        for phase, layers in sums.items():
            n_layers = max(layers) + 1
            labels = sorted({lab for per in layers.values() for lab in per})
            table = {lab: [None] * n_layers for lab in labels}
            for layer, per in layers.items():
                n = calls[phase][layer]
                for lab in labels:
                    table[lab][layer] = _r(per.get(lab, 0.0) / n)
            by_layer[phase] = table
            mean[phase] = {lab: _r(sum(x for x in vals if x is not None) / len(layers))
                           for lab, vals in table.items()}
        res = {"mean": mean, "by_layer": by_layer,
               "calls": {p: sum(c.values()) for p, c in calls.items()}}
        if self._verify_err:
            res["verify_err"] = float(torch.cat(self._verify_err).max().cpu())
        return res


@contextmanager
def _true_fp32(device_type: str):
    """Real fp32 matmuls. The kernel call usually runs under the model's bf16 autocast, which would
    otherwise run QK^T in bf16 (~1% error in p on LingBot); TF32 would too. Restored on exit, so
    the model's own math is unchanged."""
    import torch

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _r(x: float) -> float:
    return float(f"{x:.4g}")


def _scale(kwargs: dict, head_dim: int) -> float:
    """Softmax scale of the kernel call; rejects arguments the explicit softmax does not model."""
    for name in ("q_lens", "k_lens", "attn_mask"):
        assert kwargs.get(name) is None, f"attention mass: {name} is not supported"
    for name in ("causal", "is_causal"):
        assert not kwargs.get(name), f"attention mass: {name} is not supported"
    assert kwargs.get("window_size", (-1, -1)) in ((-1, -1), [-1, -1]), "attention mass: window_size not supported"
    scale = kwargs.get("softmax_scale") or kwargs.get("scale") or head_dim ** -0.5
    return scale * (kwargs.get("q_scale") or 1.0)


def _check_spans(spans: list[Span], Lk: int) -> None:
    assert spans, "attention mass: the adapter reported no key layout"
    pos = 0
    for lab, s, e in spans:
        assert s == pos and e > s, f"attention mass: key spans not contiguous at {lab}: {spans}"
        pos = e
    assert pos == Lk, f"attention mass: key spans cover {pos} keys, the call has {Lk}: {spans}"
