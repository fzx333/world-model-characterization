"""LingBot-World-Fast: block-causal attention with a configurable KV cache.

Primary testbed for cache-budget sweeps (RQ2/RQ3); supports external policies.
Upstream: third_party/lingbot-world (`WanI2VFast.generate` in wan/image2video_fast.py)

The adapter reuses the upstream pipeline object for weights, T5, VAE and scheduler,
and re-implements `generate()`'s chunk loop one chunk per `step`. Each chunk is
3 latent frames (12 video frames, 9 for the first chunk): 4 denoising forwards,
then one forward at t=0 that writes the chunk's clean K/V into the cache.

Two things differ from upstream, both without changing the math:

- Self-attention KV cache. Upstream preallocates K/V for the whole session. Here
  each layer keeps one contiguous buffer holding the retained chunks in session
  order plus the chunk being generated; it grows as chunks are added
  (`kv_alloc` phase) and `apply_policy` compacts it. Keys are cached *after* RoPE,
  so kept chunks retain their original positions. Without eviction the attended
  K/V equal upstream's token for token.
  Opt-in (model config `host_kv: {gpu_chunks: G}`, RQ3 stage 22): chunks from the G-th cached one on are kept in
  host memory and streamed back per layer (`_StreamedKVCache`), so `full` outlives GPU memory, still exactly.
- VAE. The conditioning latents are encoded 4 frames at a time and each chunk is
  decoded as soon as it is generated, carrying the causal VAE's feature cache
  across chunks instead of encoding/decoding the whole video at once.
"""

from __future__ import annotations

import logging
import sys
import time
import types
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from einops import rearrange
from PIL import Image

from wmh.config import PROJECT_ROOT
from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput
from wmh.core.memory import tensor_bytes
from wmh.workloads.camera import load_camera_dir, per_step_actions, trajectory

UPSTREAM = PROJECT_ROOT / "third_party" / "lingbot-world"
sys.path.insert(0, str(UPSTREAM))

from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS  # noqa: E402
from wan.image2video_fast import WanI2VFast  # noqa: E402
from wan.modules.model_fast import attention, causal_rope_apply  # noqa: E402
from wan.utils.cam_utils import (  # noqa: E402
    compute_relative_poses,
    get_Ks_transformed,
    get_plucker_embeddings,
    interpolate_camera_poses,
)

log = logging.getLogger(__name__)

CHUNK_LATENTS = 3          # upstream chunk_size: latent frames per chunk
REF_H, REF_W = 480, 832    # resolution intrinsics are given at (upstream convention)


@dataclass
class _Chunk:
    idx: int
    start: int     # token offset in every layer's buffer
    ntok: int


class _LayerKV:
    """One layer's K/V: retained chunks packed at [0, used), the in-flight chunk right after."""

    def __init__(self):
        self.k = self.v = None
        self.used = 0

    def write(self, k, v):
        end = self.used + k.shape[1]
        self.k[:, self.used:end] = k
        self.v[:, self.used:end] = v
        return self.k[:, :end], self.v[:, :end]


class _KVCache:
    """Chunk-granular self-attention cache shared by all layers (same layout in each)."""

    def __init__(self, num_layers: int, num_heads: int, head_dim: int, dtype, device):
        self.layers = [_LayerKV() for _ in range(num_layers)]
        self.chunks: list[_Chunk] = []
        self.shape_tail = (num_heads, head_dim)
        self.dtype, self.device = dtype, device
        self.token_bytes = 2 * num_layers * num_heads * head_dim * dtype.itemsize
        self._pending = 0

    def reserve(self, ntok: int) -> None:
        """Make room for the next chunk. Grows one layer at a time, so the transient
        overhead of reallocating is a single layer's buffer."""
        self._pending = ntok
        for layer in self.layers:
            need = layer.used + ntok
            if layer.k is not None and layer.k.shape[1] >= need:
                continue
            for name in ("k", "v"):
                new = torch.empty(1, need, *self.shape_tail, dtype=self.dtype, device=self.device)
                old = getattr(layer, name)
                if old is not None:
                    new[:, :layer.used] = old[:, :layer.used]
                setattr(layer, name, new)

    def used(self) -> int:
        """Tokens cached per layer (without the in-flight chunk)."""
        return self.layers[0].used

    def commit(self, idx: int) -> None:
        """The cache-update forward has written chunk `idx`'s clean K/V; keep it."""
        start = self.layers[0].used
        for layer in self.layers:
            layer.used += self._pending
        self.chunks.append(_Chunk(idx, start, self._pending))
        self._pending = 0

    def evict(self, keep: set[int]) -> None:
        kept = [c for c in self.chunks if c.idx in keep]
        if len(kept) == len(self.chunks):
            return
        moves, dst = [], 0
        for c in kept:
            if c.start != dst:
                moves.append((c.start, dst, c.ntok))
            c.start = dst
            dst += c.ntok
        # Left-to-right: each move's destination ends before the next move's source.
        for layer in self.layers:
            for src, d, n in moves:
                for buf in (layer.k, layer.v):
                    seg = buf[:, src:src + n]
                    buf[:, d:d + n] = seg.clone() if src - d < n else seg
            layer.used = dst
        self.chunks = kept

    def allocated_bytes(self) -> int:
        return tensor_bytes(t for layer in self.layers for t in (layer.k, layer.v) if t is not None)


class _HostPool:
    """Host slots of one chunk's K/V (all layers), page-locked with cudaHostRegister (torch's pinned allocator rounds
    each block up to a power of two). Slots are added as sessions need them, in the timed chunk of the first session
    that does, and kept for the process: a later session reuses them."""

    def __init__(self, shape: tuple, dtype):
        self.shape, self.dtype = shape, dtype
        self.slots: list[torch.Tensor] = []
        self.register_s = 0.0

    def slot(self, i: int):
        while len(self.slots) <= i:
            t0 = time.perf_counter()
            t = torch.empty(self.shape, dtype=self.dtype)
            err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed ({err}) for slot {len(self.slots)}")
            self.slots.append(t)
            self.register_s += time.perf_counter() - t0
            log.info("host K/V pool: %d slots, %.1f GiB registered (%.1f s so far)", len(self.slots),
                     tensor_bytes(self.slots) / 2**30, self.register_s)
        return self.slots[i]

    def close(self) -> None:
        for t in self.slots:
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
        self.slots = []


class _StreamedLayerKV(_LayerKV):
    """`_LayerKV` whose session continues in host memory. While the in-flight chunk is a GPU one this is `_LayerKV`
    unchanged. Otherwise the layer's whole context is assembled in the shared staging buffers, in session order: GPU
    chunks, host chunks, in-flight chunk. Same bytes in the same order as one GPU buffer would hold, so the kernel
    call is the same. All copies are on the compute stream, so they are ordered with the kernels and with each other."""

    def __init__(self, cache: "_StreamedKVCache", layer: int):
        super().__init__()
        # Weak: the cache owns its layers, and a cycle would keep a finished session's K/V on the GPU until Python's
        # cyclic GC runs (stage 23's first submission: the next session of the process ran out of memory).
        self.cache, self.layer = weakref.proxy(cache), layer

    def write(self, k, v):
        c = self.cache
        if c.pending_slot is None:
            return super().write(k, v)
        out = []
        for i, (resident, new) in enumerate(((self.k, k), (self.v, v))):
            buf, pos = c.staging[i], self.used
            buf[:, :pos] = resident[:, :pos]
            for slot in c.host:
                n = slot.shape[2]
                buf[0, pos:pos + n].copy_(slot[self.layer, i], non_blocking=True)
                pos += n
            end = pos + new.shape[1]
            buf[:, pos:end] = new
            # As in the GPU buffer, every forward overwrites the in-flight chunk; the cache-update one is last.
            c.pending_slot[self.layer, i].copy_(buf[0, pos:end], non_blocking=True)
            out.append(buf[:, :end])
        return tuple(out)


class _StreamedKVCache(_KVCache):
    """`_KVCache` whose first `gpu_chunks` cached chunks are on the GPU and the rest in host memory, streamed per layer
    (RQ3 stage 22: a `full` reference longer than GPU memory). Nothing is evicted or approximated: the cache attends to
    every chunk. Evicting is the base class's while everything is on the GPU (a policy whose budget is below
    `gpu_chunks` never leaves that path) and refused once a chunk is in host memory."""

    STAGING_STEP = 16    # staging capacity grows in steps of this many chunks

    def __init__(self, num_layers, num_heads, head_dim, dtype, device, gpu_chunks: int, pool: _HostPool):
        super().__init__(num_layers, num_heads, head_dim, dtype, device)
        assert gpu_chunks >= 1
        self.layers = [_StreamedLayerKV(self, i) for i in range(num_layers)]
        self.gpu_chunks, self.pool = gpu_chunks, pool
        self.host: list[torch.Tensor] = []           # slots of the host chunks, in session order
        self.pending_slot: torch.Tensor | None = None   # slot of the in-flight chunk, if it goes to the host
        self.staging: list[torch.Tensor] = []        # [k, v] of one layer, shared by all layers

    def used(self) -> int:
        return super().used() + sum(s.shape[2] for s in self.host)

    def reserve(self, ntok: int) -> None:
        if len(self.chunks) < self.gpu_chunks:
            return super().reserve(ntok)
        self._pending = ntok
        self.pending_slot = self.pool.slot(len(self.host))
        assert self.pending_slot.shape[2] == ntok
        need = self.used() + ntok
        if not self.staging or self.staging[0].shape[1] < need:
            step = self.STAGING_STEP * ntok
            self.staging = []    # rebuilt by every write(): nothing to copy over
            self.staging = [torch.empty(1, -(-need // step) * step, *self.shape_tail, dtype=self.dtype,
                                        device=self.device) for _ in range(2)]

    def commit(self, idx: int) -> None:
        if self.pending_slot is None:
            return super().commit(idx)
        self.chunks.append(_Chunk(idx, self.used(), self._pending))
        self.host.append(self.pending_slot)
        self.pending_slot, self._pending = None, 0

    def evict(self, keep: set[int]) -> None:
        if self.host and not {c.idx for c in self.chunks} <= keep:
            raise NotImplementedError("host_kv: can't evict once chunks are in host memory (raise gpu_chunks)")
        super().evict(keep)

    def allocated_bytes(self) -> int:
        return super().allocated_bytes() + tensor_bytes(self.staging)

    def host_bytes(self) -> int:
        return tensor_bytes(self.host)


def _self_attn_forward(self, x, seq_lens, grid_sizes, freqs, kv_cache=None, current_start=0,
                       max_attention_size=1_000_000, frame_seqlen=None, seq_lens_int=None):
    """CausalWanSelfAttention.forward with the harness cache. Same math as upstream's
    full-cache path (local_attn_size == -1): RoPE at absolute frame positions, write
    K/V, attend over everything cached so far plus the current chunk."""
    if not isinstance(kv_cache, _LayerKV):   # upstream generate() on the same model (parity test)
        return self._wmh_upstream_forward(x, seq_lens, grid_sizes, freqs, kv_cache, current_start,
                                          max_attention_size, frame_seqlen=frame_seqlen,
                                          seq_lens_int=seq_lens_int)
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    start_frame = current_start // frame_seqlen
    q = causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    k = causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    k_ctx, v_ctx = kv_cache.write(k, v)
    x = self._wmh_attention(q, k_ctx, v_ctx)   # = upstream `attention`; attn_hooks times this call
    return self.o(x.flatten(2))


class LingBotAdapter(ModelAdapter):
    name = "lingbot"

    def load(self) -> None:
        ckpt = Path(self.cfg["ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else PROJECT_ROOT / ckpt
        # Upstream picks camera vs. action control from the checkpoint path.
        assert "cam" in str(ckpt), f"LingBot ckpt path must contain 'cam': {ckpt}"
        self.wan_cfg = WAN_CONFIGS["i2v-A14B"]
        self.pipe = WanI2VFast(config=self.wan_cfg, checkpoint_dir=str(ckpt), device_id=0, rank=0)
        self.device = self.pipe.device
        self.model = self.pipe.model
        for block in self.model.blocks:
            attn = block.self_attn
            attn._wmh_upstream_forward = attn.forward
            attn.forward = types.MethodType(_self_attn_forward, attn)
            attn._wmh_attention = attention
        self._kv = None
        self._host_pool: _HostPool | None = None   # `host_kv` only

    # ---- session setup (mirrors the pre-loop part of WanI2VFast.generate) ----

    def reset(self, workload, seed: int) -> None:
        self._release()
        pipe, cfg, dev = self.pipe, self.wan_cfg, self.device
        n_chunks = workload.num_chunks
        lat_f = n_chunks * CHUNK_LATENTS
        assert lat_f <= self.model.freqs.shape[0], \
            f"{n_chunks} chunks exceed LingBot's RoPE table ({self.model.freqs.shape[0]} latent frames)"
        F = (lat_f - 1) * 4 + 1

        img_path = Path(workload.init_image)
        img = Image.open(img_path if img_path.is_absolute() else PROJECT_ROOT / img_path).convert("RGB")
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(dev)
        h, w = img.shape[1:]
        max_area = MAX_AREA_CONFIGS[self.cfg.get("size", "480*832")]
        vs, ps = cfg.vae_stride, cfg.patch_size
        lat_h = round(np.sqrt(max_area * h / w) // vs[1] // ps[1] * ps[1])
        lat_w = round(np.sqrt(max_area * w / h) // vs[2] // ps[2] * ps[2])
        h, w = lat_h * vs[1], lat_w * vs[2]
        self._lat_hw = (lat_h, lat_w)
        self._hw = (h, w)
        self._frame_seqlen = lat_h * lat_w // (ps[1] * ps[2])

        self._seed_g = torch.Generator(device=dev)
        self._seed_g.manual_seed(seed)
        self._noise = torch.randn(16, lat_f, lat_h, lat_w, dtype=torch.float32,
                                  generator=self._seed_g, device=dev)

        pipe.scheduler.set_timesteps(pipe.num_train_timesteps, shift=self.cfg.get("shift", cfg.sample_shift))
        self._timesteps = pipe.scheduler.timesteps[self.cfg.get("timesteps_index", [0, 179, 358, 679])]

        self._context = self._encode_prompt(workload.prompt)
        self._prepare_camera(workload, F, lat_f)
        self._y = self._encode_condition(img, F, lat_f)

        m = self.model
        head_dim = m.dim // m.num_heads
        self._kv = self._new_kv_cache(m.num_layers, m.num_heads, head_dim, pipe.pipe_dtype, dev)
        self._cross_kv = pipe._initialize_crossattn_cache(
            num_layers=m.num_layers, shape=[1, cfg.text_len, m.num_heads, head_dim],
            dtype=pipe.pipe_dtype, device=dev)
        self._cross_init = False
        self._chunk_idx = 0

    def _new_kv_cache(self, num_layers, num_heads, head_dim, dtype, device) -> _KVCache:
        """`_KVCache`, or with `host_kv: {gpu_chunks: G}` in the model config the host-streaming one."""
        opt = self.cfg.get("host_kv")
        if not opt:
            return _KVCache(num_layers, num_heads, head_dim, dtype, device)
        shape = (num_layers, 2, CHUNK_LATENTS * self._frame_seqlen, num_heads, head_dim)
        if self._host_pool is not None and self._host_pool.shape != shape:
            self._host_pool.close()
            self._host_pool = None
        if self._host_pool is None:
            self._host_pool = _HostPool(shape, dtype)
        return _StreamedKVCache(num_layers, num_heads, head_dim, dtype, device, opt["gpu_chunks"], self._host_pool)

    def _encode_prompt(self, prompt: str):
        """T5 runs on the GPU once per session, then goes back to the CPU so it is not
        counted in per-chunk memory (upstream's offload_model path). Uses upstream's cache."""
        import hashlib

        pipe = self.pipe
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key not in pipe._t5_cache:
            pipe.text_encoder.model.to(self.device)
            pipe._t5_cache[key] = pipe.text_encoder([prompt], self.device)
            pipe.text_encoder.model.cpu()
            torch.cuda.empty_cache()
        return pipe._t5_cache[key]

    def _prepare_camera(self, workload, F: int, lat_f: int) -> None:
        """Per-video-frame c2w (OpenCV) -> per-latent-frame relative poses, as upstream.

        `workload.meta["camera_dir"]` (poses.npy + intrinsics.npy in upstream's format)
        overrides the canonical actions; used for parity with upstream examples and for
        replaying their camera paths (`upstream_camera` builder, see `load_camera_dir`).
        """
        if workload.meta.get("camera_dir"):
            c2ws, Ks = load_camera_dir(workload.meta, root=PROJECT_ROOT)
            assert len(c2ws) >= F, f"{workload.meta['camera_dir']} has {len(c2ws)} poses, session needs {F}"
            c2ws = c2ws[:F]
            Ks = torch.from_numpy(Ks).float()
        else:
            steps = [4 * CHUNK_LATENTS - 4] + [4 * CHUNK_LATENTS] * (workload.num_chunks - 1)
            c2ws = trajectory(per_step_actions(workload.chunk_actions, steps),
                              move_step=self.cfg.get("move_step", 0.05))
            Ks = torch.tensor([self.cfg["intrinsics"]], dtype=torch.float32)
        h, w = self._hw
        Ks = get_Ks_transformed(Ks, height_org=REF_H, width_org=REF_W, height_resize=h,
                                width_resize=w, height_final=h, width_final=w)[0]
        c2ws_infer = interpolate_camera_poses(
            src_indices=np.linspace(0, F - 1, F), src_rot_mat=c2ws[:, :3, :3],
            src_trans_vec=c2ws[:, :3, 3], tgt_indices=np.linspace(0, F - 1, lat_f))
        self._abs_poses = c2ws_infer.numpy()                     # world c2w per latent frame
        c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
        self._c2ws = c2ws_infer.to(self.device)
        self._Ks = Ks.repeat(lat_f, 1).to(self.device)

    def _plucker(self, c: int):
        """Camera conditioning for chunk `c`: [1, 384, 3, lat_h, lat_w]."""
        s = slice(c * CHUNK_LATENTS, (c + 1) * CHUNK_LATENTS)
        (h, w), (lat_h, lat_w) = self._hw, self._lat_hw
        emb = get_plucker_embeddings(self._c2ws[s], self._Ks[s], h, w, only_rays_d=False)
        emb = rearrange(emb, "f (h c1) (w c2) c -> (f h w) (c c1 c2)", c1=h // lat_h, c2=w // lat_w)
        emb = rearrange(emb[None], "b (f h w) c -> b c f h w", f=CHUNK_LATENTS, h=lat_h, w=lat_w)
        return emb.to(self.pipe.param_dtype)

    def _encode_condition(self, img, F: int, lat_f: int):
        """y = [mask; VAE(image, zeros...)] for the whole session, [20, lat_f, lat_h, lat_w].

        Same encoder calls as Wan2_1_VAE.encode (first frame, then 4 frames at a time),
        but fed one group at a time so a long session never materializes F pixel frames.
        """
        vae, m = self.pipe.vae, self.pipe.vae.model
        (h, w), (lat_h, lat_w) = self._hw, self._lat_hw
        first = torch.nn.functional.interpolate(img[None].cpu(), size=(h, w), mode="bicubic")
        first = first.transpose(0, 1)[None].to(self.device)             # [1, 3, 1, h, w]
        zeros = torch.zeros(1, 3, 4, h, w, device=self.device)
        m.clear_cache()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=vae.dtype):
            outs = []
            for i in range(1 + (F - 1) // 4):
                m._enc_conv_idx = [0]
                outs.append(m.encoder(first if i == 0 else zeros,
                                      feat_cache=m._enc_feat_map, feat_idx=m._enc_conv_idx))
            mu, _ = m.conv1(torch.cat(outs, 2)).chunk(2, dim=1)
            mean, inv_std = vae.scale
            mu = (mu - mean.view(1, m.z_dim, 1, 1, 1)) * inv_std.view(1, m.z_dim, 1, 1, 1)
        m.clear_cache()   # also initializes the decoder's feature cache for this session
        msk = torch.zeros(4, lat_f, lat_h, lat_w, device=self.device)
        msk[:, 0] = 1
        return torch.cat([msk, mu.float().squeeze(0)])

    # ---- per chunk (mirrors one iteration of generate()'s chunk loop) ----

    def step(self, actions: dict, timer) -> StepOutput:
        # `actions` were already turned into the session's camera path in reset().
        pipe, model, dev = self.pipe, self.model, self.device
        c = self._chunk_idx
        s = slice(c * CHUNK_LATENTS, (c + 1) * CHUNK_LATENTS)
        ntok = CHUNK_LATENTS * self._frame_seqlen
        with timer.phase("kv_alloc"):
            self._kv.reserve(ntok)
        plucker = self._plucker(c)   # outside autocast, as upstream (fp32 matmul)

        with torch.amp.autocast("cuda", dtype=pipe.param_dtype), torch.no_grad():
            kwargs = {
                "context": [self._context[0]],
                "seq_len": ntok,
                "y": [self._y[:, s]],
                "dit_cond_dict": {"c2ws_plucker_emb": plucker.chunk(1, dim=0)},
                "kv_cache": self._kv.layers,
                "crossattn_cache": self._cross_kv,
                "current_start": c * ntok,
                "frame_seqlen": self._frame_seqlen,
            }
            latent = self._noise[:, s]
            ts = self._timesteps
            with timer.phase("denoise"):
                for j, t in enumerate(ts):
                    pred = model(x=[latent], t=torch.stack([t]).to(dev),
                                 cross_attn_first_call=not self._cross_init, **kwargs)[0]
                    self._cross_init = True
                    x0 = pipe._convert_flow_pred_to_x0(flow_pred=pred, xt=latent, timestep=t,
                                                       scheduler=pipe.scheduler)
                    if j < len(ts) - 1:
                        noise = torch.randn(x0.shape, generator=self._seed_g, device=x0.device, dtype=x0.dtype)
                        latent = pipe.scheduler.add_noise(x0, noise, ts[j + 1])
            with timer.phase("cache_update"):
                model(x=[x0], t=torch.stack([ts[-1] * 0.0]).to(dev), cross_attn_first_call=False, **kwargs)
            self._kv.commit(c)
            with timer.phase("vae_decode"):
                video = self._decode(x0)
                # Same uint8 conversion as upstream save_video: (x + 1) / 2 * 255, truncated.
                frames = ((video + 1) / 2 * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()

        self._chunk_idx += 1
        return StepOutput(frames=frames, num_frames=frames.shape[0], extra={"latent": x0})

    def _decode(self, z):
        """Decode one chunk's latents, continuing the causal decoder's feature cache."""
        vae, m = self.pipe.vae, self.pipe.vae.model
        mean, inv_std = vae.scale
        with torch.amp.autocast("cuda", dtype=vae.dtype):
            z = z[None] / inv_std.view(1, m.z_dim, 1, 1, 1) + mean.view(1, m.z_dim, 1, 1, 1)
            x = m.conv2(z)
            outs = []
            for i in range(x.shape[2]):
                m._conv_idx = [0]
                outs.append(m.decoder(x[:, :, i:i + 1], feat_cache=m._feat_map, feat_idx=m._conv_idx))
            return torch.cat(outs, 2).float().clamp_(-1, 1)[0]     # [3, T, H, W]

    # ---- cache interface ----

    def cached_chunks(self) -> list[ChunkMeta]:
        mid = CHUNK_LATENTS // 2
        return [ChunkMeta(idx=c.idx, num_tokens=c.ntok, nbytes=c.ntok * self._kv.token_bytes,
                          pose=self._abs_poses[c.idx * CHUNK_LATENTS + mid].tolist())
                for c in self._kv.chunks]

    def apply_policy(self, keep: list[int]) -> None:
        self._kv.evict(set(keep))

    def kv_cache_bytes(self) -> int:
        """Allocated self-attention K/V on the GPU, incl. `host_kv`'s staging buffers (the text cross-attention cache
        is constant and excluded)."""
        return self._kv.allocated_bytes() if self._kv else 0

    def host_kv_bytes(self) -> int:
        return self._kv.host_bytes() if isinstance(self._kv, _StreamedKVCache) else 0

    def attention_modules(self) -> list:
        return [block.self_attn for block in self.model.blocks]

    def attention_key_layout(self) -> list[tuple[int, int, int]]:
        """Retained chunks in buffer order, then the chunk being generated (denoise and
        cache_update attend to the same keys)."""
        spans = [(c.idx, c.start, c.start + c.ntok) for c in self._kv.chunks]
        used = self._kv.used()
        return spans + [(self._chunk_idx, used, used + self._kv._pending)]

    def phases(self) -> list[str]:
        return ["kv_alloc", "denoise", "cache_update", "vae_decode"]

    def _release(self) -> None:
        self._kv = self._cross_kv = self._noise = self._y = None
        torch.cuda.empty_cache()

    def close(self) -> None:
        self._release()
        if self._host_pool is not None:
            torch.cuda.synchronize()
            self._host_pool.close()
            self._host_pool = None
        self.pipe = self.model = None
        torch.cuda.empty_cache()
