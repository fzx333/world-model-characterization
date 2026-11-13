"""Matrix-Game 2.0 (universal model): block-causal, 6-latent-frame sliding-window KV cache.

Small-window baseline; supports external policies to test larger windows on revisit workloads.
Upstream: third_party/Matrix-Game/Matrix-Game-2 (`CausalInferencePipeline.inference` in
pipeline/causal_inference.py, driven by inference.py)

The adapter reuses the upstream pipeline object for weights, VAE, CLIP and scheduler, and
re-implements `inference()`'s block loop one chunk per `step`. Each chunk is 3 latent frames
(12 video frames, 9 for the first chunk) at 352x640 (880 tokens per latent frame): 3 denoising
forwards, then one forward at t=0 that writes the chunk's clean K/V into the cache.

Every block caches K/V per latent frame in self-attention; blocks 0-14 also do in their action
module (mouse: [880 spatial tokens, frames, 16, 64]; keyboard: [1, frames, 16, 64]). Upstream
keeps all three in fixed rolling buffers of `local_attn_size` = 6 latent frames, i.e. each chunk
attends to itself and the previous chunk. Per chunk: self-attn 464 MiB, mouse 155 MiB,
keyboard 0.2 MiB.

Differences from upstream, none of which change the math:

- KV cache. Each of the three caches of each layer is one contiguous buffer holding the
  retained chunks in session order plus the chunk being generated; it grows as chunks are
  added (`kv_alloc` phase) and eviction compacts all three in lockstep. Keys are cached after
  RoPE (upstream does too), so kept chunks keep their positions. `native` (no external
  policy) evicts down to upstream's window after each chunk, so it attends to exactly
  upstream's tokens. Self-attention runs through our own forward; the action module runs
  upstream's code on dicts that point into our buffers, positioned so upstream's rolling
  branch never triggers, with its window lifted while the harness cache is in use.
- Cache bookkeeping is on the CPU: upstream's GPU index tensors force a host sync on every
  cache access; in the action module ours are CPU tensors, so `.item()` doesn't sync.
- Mouse/keyboard caches exist only for the blocks that have an action module (upstream
  allocates them for all 30).
- VAE. The conditioning latents are encoded one 4-frame group at a time instead of building
  the whole session's (mostly zero) pixel video first. Upstream's `tiled=True` encode at
  352x640 is a single full-frame tile with an all-ones mask, i.e. a plain encode.

Canonical actions follow WBench's keyboard/mouse reference mapping
(third_party/WBench/src/models/action/actions.py): keyboard [W, S, A, D] from the sign of
`move`, mouse [pitch, yaw] = +-`cam_value` (0.1, upstream's CAM_VALUE) from the sign of
pitch/yaw; magnitudes are not used. `workload.meta["action_file"]` (.npz with per-video-frame
`keyboard_condition` [F, 4] and `mouse_condition` [F, 2]) overrides them; used for parity.
"""

from __future__ import annotations

import logging
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from wmh.config import PROJECT_ROOT
from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput
from wmh.core.memory import tensor_bytes
from wmh.workloads.camera import _move_vec, per_step_actions, trajectory

UPSTREAM = PROJECT_ROOT / "third_party" / "Matrix-Game" / "Matrix-Game-2"
sys.path.insert(0, str(UPSTREAM))

from diffusers.utils import load_image  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from demo_utils.constant import ZERO_VAE_CACHE  # noqa: E402
from demo_utils.vae_block3 import VAEDecoderWrapper  # noqa: E402
from pipeline.causal_inference import CausalInferencePipeline, cond_current  # noqa: E402
from utils.wan_wrapper import WanDiffusionWrapper  # noqa: E402
from wan.modules import causal_model  # noqa: E402
from wan.vae.wanx_vae import get_wanx_vae_wrapper  # noqa: E402

log = logging.getLogger(__name__)

CHUNK_LATENTS = 3              # upstream num_frame_per_block
H, W = 352, 640                # upstream frame size (inference.py)
UNBOUNDED = 1 << 30            # action-module attention window while the harness cache is in use


class _Stream:
    """One K/V buffer [B, T, heads, dim] (one layer's self-attention, mouse or keyboard cache):
    retained chunks packed at [0, used) along T, the in-flight chunk right after."""

    def __init__(self, batch: int, heads: int, dim: int, per_chunk: int):
        self.k = self.v = None
        self.used = 0
        self.batch, self.tail, self.per_chunk = batch, (heads, dim), per_chunk

    def write(self, k, v):
        end = self.used + k.shape[1]
        self.k[:, self.used:end] = k
        self.v[:, self.used:end] = v
        return self.k[:, :end], self.v[:, :end]


class _HostPool:
    """Host memory for offloaded chunks (re-admission): fixed-size slots of one chunk's K/V each,
    page-locked with cudaHostRegister so copies run at full PCIe speed. Not torch's pinned allocator,
    which rounds every block up to a power of two (619 MiB -> 1 GiB). Kept for the whole process:
    slots are handed back at each session reset, registration is paid once."""

    def __init__(self, slot_bytes: int):
        self.slot_bytes = slot_bytes
        self.slots: list[torch.Tensor] = []
        self.free: list[int] = []
        self.register_s = 0.0

    def ensure(self, n: int) -> None:
        import time

        t0 = time.perf_counter()
        cudart = torch.cuda.cudart()
        while len(self.slots) < n:
            t = torch.empty(self.slot_bytes, dtype=torch.uint8)
            err = cudart.cudaHostRegister(t.data_ptr(), self.slot_bytes, 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed ({err}) for slot {len(self.slots)}")
            self.free.append(len(self.slots))
            self.slots.append(t)
        self.register_s += time.perf_counter() - t0

    def take(self) -> int:
        if not self.free:
            raise RuntimeError("host K/V pool exhausted")
        return self.free.pop()

    def release_all(self) -> None:
        self.free = list(range(len(self.slots)))

    @property
    def nbytes(self) -> int:
        return len(self.slots) * self.slot_bytes

    def close(self) -> None:
        cudart = torch.cuda.cudart()
        for t in self.slots:
            cudart.cudaHostUnregister(t.data_ptr())
        self.slots, self.free = [], []


class _KVCache:
    """Chunk-granular cache over all streams of all layers. Every chunk has the same size in a
    given stream, so a chunk's offset is its slot (position in `chunks`) times `per_chunk`.
    Retained chunks are always in session order (also after a restore).

    With a host pool (`enable_offload`), a chunk's K/V is copied to a host slot the first time it is
    evicted (K/V of a committed chunk never changes, so later evictions just drop it) and `restore`
    copies it back."""

    def __init__(self, streams: list[_Stream], dtype, device):
        self.streams = streams
        self.chunks: list[int] = []      # session chunk idx per slot, oldest first
        self.dtype, self.device = dtype, device
        self.chunk_bytes = sum(2 * s.batch * s.per_chunk * math.prod(s.tail) * dtype.itemsize
                               for s in streams)
        self.pool: _HostPool | None = None
        self.host: dict[int, int] = {}   # chunk idx -> pool slot holding its K/V

    def _host_views(self, slot: int) -> list[tuple]:
        """(k, v) views of a host slot, one pair per stream, shaped like one chunk of that stream."""
        flat, off, out = self.pool.slots[slot], 0, []
        for s in self.streams:
            shape = (s.batch, s.per_chunk, *s.tail)
            n = math.prod(shape) * self.dtype.itemsize
            pair = []
            for _ in range(2):
                pair.append(flat[off:off + n].view(self.dtype).view(shape))
                off += n
            out.append(tuple(pair))
        return out

    def reserve(self, chunks: int | None = None) -> None:
        """Make room for `chunks` chunks (default: the retained ones plus the next), one buffer at a
        time (transient overhead: one buffer)."""
        for s in self.streams:
            need = s.used + s.per_chunk if chunks is None else chunks * s.per_chunk
            if s.k is not None and s.k.shape[1] >= need:
                continue
            for name in ("k", "v"):
                new = torch.empty(s.batch, need, *s.tail, dtype=self.dtype, device=self.device)
                old = getattr(s, name)
                if old is not None:
                    new[:, :s.used] = old[:, :s.used]
                setattr(s, name, new)

    def commit(self, idx: int) -> None:
        """The cache-update forward has written chunk `idx`'s clean K/V; keep it."""
        for s in self.streams:
            s.used += s.per_chunk
        self.chunks.append(idx)

    def evict(self, keep: set[int]) -> None:
        slots = [i for i, idx in enumerate(self.chunks) if idx in keep]
        if len(slots) == len(self.chunks):
            return
        if self.pool is not None:   # offload: copy out before compaction overwrites (same stream)
            for i, idx in enumerate(self.chunks):
                if idx in keep or idx in self.host:
                    continue
                slot = self.pool.take()
                for s, (hk, hv) in zip(self.streams, self._host_views(slot)):
                    n = s.per_chunk
                    hk.copy_(s.k[:, i * n:(i + 1) * n], non_blocking=True)
                    hv.copy_(s.v[:, i * n:(i + 1) * n], non_blocking=True)
                self.host[idx] = slot
        # Left to right; whole-chunk slots never overlap (src > dst).
        moves = [(src, dst) for dst, src in enumerate(slots) if src != dst]
        for s in self.streams:
            n = s.per_chunk
            for src, dst in moves:
                for buf in (s.k, s.v):
                    buf[:, dst * n:(dst + 1) * n] = buf[:, src * n:(src + 1) * n]
            s.used = len(slots) * n
        self.chunks = [self.chunks[i] for i in slots]

    def restore(self, want: set[int]) -> None:
        """Bring offloaded chunks in `want` back, each into its session-order slot (so the layout is
        the same as if they had never left). Capacity grows only if the cache would exceed it."""
        new = sorted(set(want) - set(self.chunks))
        if not new:
            return
        missing = [i for i in new if i not in self.host]
        if missing:
            raise KeyError(f"chunks {missing} are neither cached nor offloaded")
        final = sorted(self.chunks + new)
        self.reserve(len(final))
        pos = {idx: p for p, idx in enumerate(final)}
        # Right to left: each chunk moves right (dst >= src) into space already vacated.
        moves = [(src, pos[idx]) for src, idx in enumerate(self.chunks) if pos[idx] != src]
        for s in self.streams:
            n = s.per_chunk
            for src, dst in reversed(moves):
                for buf in (s.k, s.v):
                    buf[:, dst * n:(dst + 1) * n] = buf[:, src * n:(src + 1) * n]
        for idx in new:
            p = pos[idx]
            for s, (hk, hv) in zip(self.streams, self._host_views(self.host[idx])):
                n = s.per_chunk
                s.k[:, p * n:(p + 1) * n].copy_(hk, non_blocking=True)
                s.v[:, p * n:(p + 1) * n].copy_(hv, non_blocking=True)
        for s in self.streams:
            s.used = len(final) * s.per_chunk
        self.chunks = final

    def offloaded(self) -> list[int]:
        resident = set(self.chunks)
        return sorted(i for i in self.host if i not in resident)

    def allocated_bytes(self) -> int:
        return tensor_bytes(t for s in self.streams for t in (s.k, s.v) if t is not None)


def _self_attn_forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None,
                       current_start=0, cache_start=None):
    """CausalWanSelfAttention.forward with the harness cache: same math as upstream's cached
    path. RoPE at absolute frame positions, write K/V, attend over everything retained plus
    the current chunk."""
    if not isinstance(kv_cache, _Stream):   # upstream inference() on the same model (parity test)
        return self._wmh_upstream_forward(x, seq_lens, grid_sizes, freqs, block_mask, kv_cache,
                                          current_start, cache_start)
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    start_frame = current_start // math.prod(grid_sizes[1:].tolist())
    q = causal_model.causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    k = causal_model.causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    k_ctx, v_ctx = kv_cache.write(k, v)
    x = self._wmh_attention(q, k_ctx, v_ctx)   # = upstream `attention`; attn_hooks times this call
    return self.o(x.flatten(2))


def _resizecrop(image, th, tw):
    """inference.py InteractiveGameInference._resizecrop: center crop to th:tw."""
    w, h = image.size
    if h / w > th / tw:
        new_w = int(w)
        new_h = int(new_w * th / tw)
    else:
        new_h = int(h)
        new_w = int(new_h * tw / th)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def keyboard_mouse(action: dict, cam_value: float) -> tuple[list[float], list[float]]:
    """Canonical action -> Matrix-Game 2.0 universal conditioning (WBench reference mapping):
    keyboard [W, S, A, D], mouse [pitch, yaw] (+ = up / right)."""
    right, fwd = _move_vec(action.get("move", "none"))
    keyboard = [float(fwd > 0), float(fwd < 0), float(right < 0), float(right > 0)]
    mouse = [float(np.sign(action.get("pitch", 0.0))) * cam_value,
             float(np.sign(action.get("yaw", 0.0))) * cam_value]
    return keyboard, mouse


def chunk_frames(c: int) -> int:
    """Video frames in chunk `c` (the first latent frame decodes to a single frame)."""
    return 4 * CHUNK_LATENTS - 3 if c == 0 else 4 * CHUNK_LATENTS


class MatrixGameAdapter(ModelAdapter):
    name = "matrixgame"

    def load(self) -> None:
        ckpt = Path(self.cfg["ckpt"])
        self.ckpt = ckpt if ckpt.is_absolute() else PROJECT_ROOT / ckpt
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        # As InteractiveGameInference._init_models in inference.py.
        self.mg_cfg = OmegaConf.load(UPSTREAM / self.cfg.get("config", "configs/inference_yaml/inference_universal.yaml"))
        generator = WanDiffusionWrapper(model_config=str(UPSTREAM / self.mg_cfg.model_kwargs.model_config),
                                        timestep_shift=self.mg_cfg.model_kwargs.timestep_shift, is_causal=True)
        decoder = VAEDecoderWrapper()
        vae_sd = torch.load(self.ckpt / "Wan2.1_VAE.pth", map_location="cpu")
        decoder.load_state_dict({k: v for k, v in vae_sd.items() if "decoder." in k or "conv2" in k})
        decoder.to(self.device, torch.float16)
        decoder.requires_grad_(False)
        decoder.eval()
        if self.cfg.get("compile_vae_decoder", True):
            decoder.compile(mode="max-autotune-no-cudagraphs")
        pipe = CausalInferencePipeline(self.mg_cfg, generator=generator, vae_decoder=decoder)
        pipe.generator.load_state_dict(load_file(self.ckpt / self.cfg.get("dit", "base_distilled_model/base_distill.safetensors")))
        self.pipe = pipe.to(device=self.device, dtype=self.dtype)
        self.pipe.vae_decoder.to(torch.float16)
        vae = get_wanx_vae_wrapper(str(self.ckpt), torch.float16)
        vae.requires_grad_(False)
        vae.eval()
        self.vae = vae.to(self.device, self.dtype)

        self.model = self.pipe.generator.model
        for block in self.model.blocks:
            attn = block.self_attn
            attn._wmh_upstream_forward = attn.forward
            attn.forward = types.MethodType(_self_attn_forward, attn)
            attn._wmh_attention = causal_model.attention
        self._action_modules = [b.action_model for b in self.model.blocks if b.action_model is not None]
        self.native_keep = self.model.local_attn_size // CHUNK_LATENTS - 1   # previous chunks attended
        self.frame_seqlen = (H // 8) * (W // 8) // 4                         # 880
        self._kv = None
        self._pool: _HostPool | None = None   # host slots for re-admission, created on first use

    # ---- session setup (mirrors generate_videos() up to pipeline.inference) ----

    def reset(self, workload, seed: int) -> None:
        self._release()
        dev, dt = self.device, self.dtype
        n_chunks = workload.num_chunks
        lat_f = n_chunks * CHUNK_LATENTS
        assert lat_f <= self.model.freqs.shape[0], \
            f"{n_chunks} chunks exceed Matrix-Game's RoPE table ({self.model.freqs.shape[0]} latent frames)"
        F = (lat_f - 1) * 4 + 1

        img_path = Path(workload.init_image)
        image = load_image(str(img_path if img_path.is_absolute() else PROJECT_ROOT / img_path))
        frame_process = v2.Compose([v2.Resize(size=(H, W), antialias=True), v2.ToTensor(),
                                    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
        image = frame_process(_resizecrop(image, H, W))[None, :, None].to(dtype=dt, device=dev)

        with torch.no_grad():
            img_cond = self._encode_condition(image, lat_f)
            mask = torch.ones_like(img_cond)
            mask[:, :, 1:] = 0
            visual_context = self.vae.clip.encode_video(image)
        self._seed_g = torch.Generator(device=dev)
        self._seed_g.manual_seed(seed)
        self._noise = torch.randn([1, 16, lat_f, H // 8, W // 8], device=dev, dtype=dt, generator=self._seed_g)

        keyboard, mouse = self._conditions(workload, F)
        self._cond = {
            "cond_concat": torch.cat([mask[:, :4], img_cond], dim=1).to(device=dev, dtype=dt),
            "visual_context": visual_context.to(device=dev, dtype=dt),
            "mouse_cond": mouse[None].to(device=dev, dtype=dt),
            "keyboard_cond": keyboard[None].to(device=dev, dtype=dt),
        }
        steps = [chunk_frames(0) - 1] + [chunk_frames(1)] * (n_chunks - 1)
        self._poses = trajectory(per_step_actions(workload.chunk_actions, steps),
                                 move_step=self.cfg.get("move_step", 0.3))   # nominal, per video frame

        m = self.model
        self._self_kv = [_Stream(1, m.num_heads, m.dim // m.num_heads, CHUNK_LATENTS * self.frame_seqlen)
                         for _ in m.blocks]
        # The action module reads/writes upstream-format dicts (None for blocks without one);
        # `_action_kv` pairs each with its stream, re-pointed before every chunk.
        self._mouse_dicts, self._kb_dicts = [None] * len(m.blocks), [None] * len(m.blocks)
        self._action_kv = []
        for i, block in enumerate(m.blocks):
            a = block.action_model
            if a is None:
                continue
            self._mouse_dicts[i], self._kb_dicts[i] = self._cache_dict(), self._cache_dict()
            self._action_kv += [
                (self._mouse_dicts[i], _Stream(self.frame_seqlen, a.heads_num,
                                               a.proj_mouse.in_features // a.heads_num, CHUNK_LATENTS)),
                (self._kb_dicts[i], _Stream(1, a.heads_num, a.proj_keyboard.in_features // a.heads_num,
                                            CHUNK_LATENTS)),
            ]
        self._kv = _KVCache(self._self_kv + [s for _, s in self._action_kv], dt, dev)
        self.pipe._initialize_crossattn_cache(batch_size=1, dtype=dt, device=dev)
        self._cross_kv = self.pipe.crossattn_cache
        self._vae_cache = [None] * len(ZERO_VAE_CACHE)
        self._external = False
        self._chunk_idx = 0
        self._n_chunks = n_chunks
        if self._pool is not None:
            self._pool.release_all()

    @staticmethod
    def _cache_dict() -> dict:
        return {"k": None, "v": None,
                "global_end_index": torch.zeros(1, dtype=torch.long),   # CPU: .item() doesn't sync
                "local_end_index": torch.zeros(1, dtype=torch.long)}

    def _encode_condition(self, image, lat_f: int):
        """VAE latents of [image, zeros...] for the whole session, [1, 16, lat_f, 44, 80].

        Same calls as upstream's VideoVAE_.encode (first frame, then 4 frames at a time,
        conv1 over the concatenation), fed one group at a time.
        """
        wan_vae = self.vae.vae
        m = wan_vae.model
        zeros = torch.zeros(1, 3, 4, H, W, dtype=image.dtype, device=image.device)
        m.clear_cache()
        outs = []
        for i in range(lat_f):
            m._enc_conv_idx = [0]
            outs.append(m.encoder(image if i == 0 else zeros, feat_cache=m._enc_feat_map,
                                  feat_idx=m._enc_conv_idx))
        mu, _ = m.conv1(torch.cat(outs, 2)).chunk(2, dim=1)
        mean, inv_std = (s.to(dtype=mu.dtype, device=mu.device) for s in wan_vae.scale)
        mu = (mu - mean.view(1, m.z_dim, 1, 1, 1)) * inv_std.view(1, m.z_dim, 1, 1, 1)
        m.clear_cache()
        return mu

    def _conditions(self, workload, F: int):
        """Per-video-frame keyboard [F, 4] and mouse [F, 2] conditioning."""
        if workload.meta.get("action_file"):
            path = Path(workload.meta["action_file"])
            d = np.load(path if path.is_absolute() else PROJECT_ROOT / path)
            keyboard, mouse = d["keyboard_condition"], d["mouse_condition"]
            assert len(keyboard) >= F and len(mouse) >= F, f"{path} has fewer than {F} frames"
            return torch.from_numpy(keyboard[:F]).float(), torch.from_numpy(mouse[:F]).float()
        keyboard, mouse = [], []
        for c, action in enumerate(workload.chunk_actions):
            kb, ms = keyboard_mouse(action, self.cfg.get("cam_value", 0.1))
            keyboard += [kb] * chunk_frames(c)
            mouse += [ms] * chunk_frames(c)
        return torch.tensor(keyboard), torch.tensor(mouse)

    # ---- per chunk (mirrors one iteration of inference()'s block loop) ----

    def step(self, actions: dict, timer) -> StepOutput:
        # `actions` were already turned into the session's conditioning in reset().
        pipe, dev = self.pipe, self.device
        c = self._chunk_idx
        start = c * CHUNK_LATENTS
        self._unpoint_action_caches()   # else the dicts keep the old buffers alive through the grow
        with timer.phase("kv_alloc"):
            self._kv.reserve()
        self._point_action_caches(start)
        cond = cond_current(self._cond, start, CHUNK_LATENTS, mode="universal")
        kwargs = {
            "conditional_dict": cond,
            "kv_cache": self._self_kv,
            "kv_cache_mouse": self._mouse_dicts,
            "kv_cache_keyboard": self._kb_dicts,
            "crossattn_cache": self._cross_kv,
            "current_start": start * self.frame_seqlen,
        }
        steps = pipe.denoising_step_list
        latent = self._noise[:, :, start:start + CHUNK_LATENTS]
        with torch.no_grad(), self._action_window_unbounded():
            with timer.phase("denoise"):
                for j, t in enumerate(steps):
                    timestep = torch.ones([1, CHUNK_LATENTS], device=dev, dtype=torch.int64) * t
                    _, x0 = pipe.generator(noisy_image_or_video=latent, timestep=timestep, **kwargs)
                    if j < len(steps) - 1:
                        flat = rearrange(x0, "b c f h w -> (b f) c h w")
                        noise = torch.empty_like(flat).normal_(generator=self._seed_g)   # = randn_like
                        latent = pipe.scheduler.add_noise(
                            flat, noise, steps[j + 1] * torch.ones([CHUNK_LATENTS], device=dev, dtype=torch.long))
                        latent = rearrange(latent, "(b f) c h w -> b c f h w", b=x0.shape[0])
            with timer.phase("cache_update"):
                pipe.generator(noisy_image_or_video=x0, timestep=torch.ones_like(timestep) * self.mg_cfg.context_noise,
                               **kwargs)
            self._kv.commit(c)
            if not self._external:   # native: upstream's rolling window
                self._kv.evict(set(self._kv.chunks[len(self._kv.chunks) - self.native_keep:]))
            with timer.phase("vae_decode"):
                video, self._vae_cache = pipe.vae_decoder(x0.transpose(1, 2).half(), *self._vae_cache)
                # Same uint8 conversion as inference.py: (x + 1) * 127.5, clipped, truncated.
                frames = ((video[0].float() + 1) * 127.5).clip(0, 255).to(torch.uint8)
                frames = frames.permute(0, 2, 3, 1).cpu().numpy()

        self._chunk_idx += 1
        return StepOutput(frames=frames, num_frames=frames.shape[0], extra={"latent": x0[0]})

    def _unpoint_action_caches(self) -> None:
        for d, _ in self._action_kv:
            d["k"] = d["v"] = None

    def _point_action_caches(self, start_frame: int) -> None:
        """Point the action module's upstream-format dicts at our buffers so its cached
        branch writes the chunk at [used, used + 3) and attends to [0, used + 3):
        local_end = used + current_end - global_end with global_end = the chunk's start."""
        for d, s in self._action_kv:
            d["k"], d["v"] = s.k, s.v
            d["local_end_index"].fill_(s.used)
            d["global_end_index"].fill_(start_frame)

    @contextmanager
    def _action_window_unbounded(self):
        """Upstream's action module attends to the last `local_attn_size` cached frames; with
        the harness cache, what is retained is the window."""
        saved = [a.local_attn_size for a in self._action_modules]
        for a in self._action_modules:
            a.local_attn_size = UNBOUNDED
        try:
            yield
        finally:
            for a, n in zip(self._action_modules, saved):
                a.local_attn_size = n

    # ---- cache interface ----

    def _meta(self, c: int, **extra) -> ChunkMeta:
        # Pose at the chunk's middle latent frame (video frame 4i - 3 for latent i >= 1).
        return ChunkMeta(idx=c, num_tokens=CHUNK_LATENTS * self.frame_seqlen, nbytes=self._kv.chunk_bytes,
                         pose=self._poses[4 * (c * CHUNK_LATENTS + 1) - 3].tolist(), extra=extra)

    def cached_chunks(self) -> list[ChunkMeta]:
        return [self._meta(c) for c in self._kv.chunks]

    def offloaded_chunks(self) -> list[ChunkMeta]:
        return [self._meta(c, offloaded=True) for c in self._kv.offloaded()]

    def enable_offload(self) -> None:
        """Host slots for every chunk of the session (37 GiB for 61 chunks), registered once per
        process and reused by later sessions; done here, outside the timed chunks."""
        if self._pool is None:
            self._pool = _HostPool(self._kv.chunk_bytes)
        if len(self._pool.slots) < self._n_chunks:
            self._pool.ensure(self._n_chunks)
            log.info("host K/V pool: %d slots x %.0f MiB = %.1f GiB registered (%.1f s so far)",
                     len(self._pool.slots), self._pool.slot_bytes / 2**20, self._pool.nbytes / 2**30,
                     self._pool.register_s)
        self._kv.pool = self._pool

    def host_kv_bytes(self) -> int:
        return len(self._kv.host) * self._kv.chunk_bytes if self._kv else 0

    def apply_policy(self, keep: list[int]) -> None:
        self._external = True
        keep = set(keep)
        self._kv.evict(keep)
        if self._kv.pool is not None and not keep <= set(self._kv.chunks):
            self._unpoint_action_caches()   # a grow must not keep the old buffers alive
            self._kv.restore(keep)

    def kv_cache_bytes(self) -> int:
        """Allocated self-attention + mouse + keyboard K/V (the image cross-attention cache is
        constant and excluded)."""
        return self._kv.allocated_bytes() if self._kv else 0

    def attention_modules(self) -> list:
        return [block.self_attn for block in self.model.blocks]

    def attention_key_layout(self) -> list[tuple[int, int, int]]:
        """Self-attention keys: retained chunks by slot, then the chunk being generated."""
        n = CHUNK_LATENTS * self.frame_seqlen
        ids = self._kv.chunks + [self._chunk_idx]
        return [(idx, i * n, (i + 1) * n) for i, idx in enumerate(ids)]

    def phases(self) -> list[str]:
        return ["kv_alloc", "denoise", "cache_update", "vae_decode"]

    def _release(self) -> None:
        self._kv = self._cross_kv = self._noise = self._cond = self._vae_cache = None
        self._mouse_dicts = self._kb_dicts = self._action_kv = self._self_kv = None
        torch.cuda.empty_cache()

    def close(self) -> None:
        self._release()
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        self.pipe = self.model = self.vae = None
        torch.cuda.empty_cache()
