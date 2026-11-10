"""HY-World 1.5 (WorldPlay, autoregressive distilled model): reconstituted context memory.

Run with its built-in memory (`native`), or with the `ctx_sources` ablation of that memory
(`apply_policy` is not supported: the context is chosen inside `step()`, see "Context ablation").
Upstream: third_party/HY-World (`HunyuanVideo_1_5_Pipeline._ar_rollout_inner` in
hyvideo/pipelines/worldplay_video_pipeline.py, driven by hyvideo/generate.py as in run.sh's
distilled command).

Each chunk is 4 latent frames (16 video frames at 24 fps, 13 for the first chunk) at 480x832
(30x52 = 1560 tokens per latent frame), generated in 4 denoising steps. There is no growing
KV cache: before every chunk upstream

1. *retrieves* context frames by camera pose (`select_aligned_memory_frames`): the first chunk,
   the 3 most recent chunks, and the one older chunk whose view overlaps the new chunk's most
   (Monte-Carlo FOV overlap of 50k points against every older chunk, so this grows linearly
   with session length), i.e. at most 5 chunks = 20 latent frames;
2. *rebuilds* the vision K/V cache from scratch by running the transformer over those frames'
   stored latents at timestep 14 (`cache_update`), with RoPE positions re-assigned 0..n-1
   ("temporal reframing"), so the current chunk always sits at positions n..n+3;
3. denoises the chunk against text K/V (computed once per session) + that context.

Each layer caches K and V twice (a RoPE copy and a ProPE camera-encoded copy, stacked on the
batch dim): 2 x 2 x 16 heads x 128 x 1560 tokens x 54 layers x 2 B = 1.29 GiB per latent frame,
5.2 GiB per chunk, 25.9 GiB for a full 20-frame context. While the new cache is built the old
one is still referenced (upstream passes it in and reassigns the result), so peak memory holds
both; the adapter keeps that behavior.

The adapter calls upstream's `create_pipeline` and `__call__` unchanged; `__call__` is stopped
where it would call `ar_rollout`, so all conditioning (prompt, byT5, SigLIP, image latents,
noise, timesteps) is upstream's. `step` is one iteration of `_ar_rollout_inner`'s chunk loop.
Differences from upstream, none of which change the math:

- VAE decode is streamed: each chunk's latent frames go through the decoder as they are
  generated, carrying the decoder's causal feature cache across chunks. Upstream decodes the
  whole session at the end with the same frame-by-frame loop (`vae.decode` without tiling), so
  the outputs are identical. The VAE stays on the GPU during a session (upstream offloads it
  between its encode and decode, a constant ~2.5 GB).
- Vision self-attention goes through a copy of upstream's `sequence_parallel_attention_vision`
  (without the sequence-parallel and SageAttention branches, both off here) so the SDPA call
  is `block._wmh_attention` for `attn_hooks`; outside `step()` the original runs.
- The 50k Monte-Carlo points used by retrieval are drawn from a CPU generator seeded with the
  session seed. Upstream draws them from the (never seeded) global CPU RNG.

Context ablation (`ctx_sources` policy, given to `set_context_policy`): each context chunk of
upstream's selection is tagged with the roles it plays for chunk c (`ChunkMeta.extra["sources"]`):
`sink` (chunk 0), `recent` (chunks c-3..c-1) and `retrieved` (anything else: the chunk retrieval
picked by view overlap, or chunk 1 at c = 5, where upstream still keeps every earlier frame and
chunk 1 is the only retrieval candidate). The policy keeps a chunk if any of its roles is enabled;
the kept frames then go through upstream's cache rebuild unchanged (positions reassigned 0..n-1 as
upstream always does, so a shorter context is the same situation as upstream's first chunks). When
`retrieved` is off, retrieval is not run at all (its result would be dropped), so systems numbers
are the variant's own; the frames are what upstream selects minus the retrieved chunk. An empty
context (e.g. sink and recent off before the first retrieval) generates the chunk from text and
SigLIP image K/V alone, as chunk 0 is. With every source on, the output is native's bit-for-bit
(tests/test_parity_hyworld.py). Not ablated: the SigLIP embedding of the start image, which sits in
the text K/V for the whole session.

Canonical actions follow WBench's HY-WorldPlay reference adapter
(third_party/WBench/examples/hy_worldplay/navigation_to_poses.py), which is upstream's pose-string
convention: per latent frame, forward/right +-0.08 and yaw/pitch +-3 deg from the action's signs
(magnitudes not used), integrated with upstream's `generate_camera_trajectory_local`, with the
default intrinsics; upstream's `pose_to_input` then derives w2c, normalized K and the discrete
action labels. `workload.meta["pose"]` (an upstream pose string such as "w-31" or a pose JSON
path) overrides the actions; used for parity.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from einops import repeat

from wmh.config import PROJECT_ROOT
from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput
from wmh.core.attn_mass import KEY_TEXT, QK_LAYOUT_ATTR, merge_spans
from wmh.core.memory import tensor_bytes
from wmh.workloads.camera import _move_vec

UPSTREAM = PROJECT_ROOT / "third_party" / "HY-World"
sys.path.insert(0, str(UPSTREAM))

# hyvideo.generate initializes the (single-process) parallel state and the CUDA device at import.
import hyvideo.generate as hy_generate  # noqa: E402
from hyvideo.commons.infer_state import initialize_infer_state  # noqa: E402
from hyvideo.generate_custom_trajectory import generate_camera_trajectory_local  # noqa: E402
from hyvideo.models.transformers import worldplay_1_5_transformer as hy_transformer  # noqa: E402
from hyvideo.pipelines import worldplay_video_pipeline as hy_pipeline  # noqa: E402
from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline  # noqa: E402
from hyvideo.utils.retrieval_context import generate_points_in_sphere, select_aligned_memory_frames  # noqa: E402

CHUNK_LATENTS = 4                 # generate.py: chunk_latent_frames = 4 for model_type "ar"
MEMORY_FRAMES = 20                # _ar_rollout_inner's select_aligned_memory_frames arguments
TEMPORAL_CONTEXT = 12
STABILIZATION_LEVEL = 15          # context K/V are computed at timestep STABILIZATION_LEVEL - 1
FORWARD_SPEED = 0.08              # per latent frame (upstream parse_pose_string / WBench)
TURN_SPEED = np.deg2rad(3)        # yaw and pitch, per latent frame
DEFAULT_INTRINSIC = [[969.6969696969696, 0.0, 960.0], [0.0, 969.6969696969696, 540.0], [0.0, 0.0, 1.0]]

# hyvideo/generate.py defaults with run.sh's distilled command (sage, fp8, VAE parallel, compile off)
INFER_ARGS = SimpleNamespace(use_sageattn=False, sage_blocks_range="0-53", enable_torch_compile=False,
                             use_fp8_gemm=False, quant_type="fp8-per-block", include_patterns="double_blocks",
                             use_vae_parallel=False)


class _Captured(Exception):
    """Raised in place of `ar_rollout` to stop upstream's __call__ once conditioning is ready."""


def chunk_frames(c: int) -> int:
    """Video frames in chunk `c` (the first latent frame decodes to a single frame)."""
    return 4 * CHUNK_LATENTS - 3 if c == 0 else 4 * CHUNK_LATENTS


def canonical_motions(chunk_actions: list[dict]) -> list[dict]:
    """Canonical chunk actions -> upstream per-latent-frame motions (WBench `navigation_to_poses`
    with one 4-latent chunk per action; the first chunk has 3 motions after the initial pose)."""
    motions = []
    for c, action in enumerate(chunk_actions):
        right, fwd = _move_vec(action.get("move", "none"))
        yaw, pitch = action.get("yaw", 0.0), action.get("pitch", 0.0)
        motion = {}
        if fwd:
            motion["forward"] = FORWARD_SPEED * np.sign(fwd)
        if right:
            motion["right"] = FORWARD_SPEED * np.sign(right)
        if yaw:
            motion["yaw"] = TURN_SPEED * np.sign(yaw)
        if pitch:
            motion["pitch"] = TURN_SPEED * np.sign(pitch)
        motions += [motion] * (CHUNK_LATENTS - 1 if c == 0 else CHUNK_LATENTS)
    return motions


def pose_json_from_actions(chunk_actions: list[dict]) -> dict:
    poses = generate_camera_trajectory_local(canonical_motions(chunk_actions))
    return {str(i): {"extrinsic": p.tolist(), "K": DEFAULT_INTRINSIC} for i, p in enumerate(poses)}


def _vision_attention(query, key, value, block_idx=None, kv_cache=None, cache_vision=False, *,
                      blocks, original, active):
    """hyvideo/models/transformers/modules/attention.py `sequence_parallel_attention_vision`
    without sequence parallelism / SageAttention, the SDPA call going through
    `blocks[block_idx]._wmh_attention`. Outside the adapter's step(), upstream's own runs."""
    if not active():
        return original(query, key, value, block_idx=block_idx, kv_cache=kv_cache, cache_vision=cache_vision)
    query = torch.cat(query, dim=0).transpose(1, 2)      # (rope, prope) -> [2, H, S, D]
    key = torch.cat(key, dim=0).transpose(1, 2)
    value = torch.cat(value, dim=0).transpose(1, 2)
    layer = kv_cache[block_idx]
    vision_kv = {"k_vision": key, "v_vision": value} if cache_vision else {}
    if not cache_vision and layer["k_vision"] is not None:
        key = torch.cat([layer["k_vision"], key], dim=2)
        value = torch.cat([layer["v_vision"], value], dim=2)
    key = torch.cat([repeat(layer["k_txt"], "B H S D->(B R) H S D", R=2), key], dim=2)
    value = torch.cat([repeat(layer["v_txt"], "B H S D->(B R) H S D", R=2), value], dim=2)
    hidden = blocks[block_idx]._wmh_attention(query, key, value)   # attn_hooks times this call
    hidden = hidden.transpose(1, 2)
    b, s, _, _ = hidden.shape
    hidden, hidden_prope = torch.chunk(hidden.reshape(b, s, -1), chunks=2, dim=0)
    return hidden, hidden_prope, vision_kv


class HYWorldAdapter(ModelAdapter):
    name = "hyworld"
    context_in_step = True

    def load(self) -> None:
        ckpt = Path(self.cfg["ckpt"])
        self.ckpt = ckpt if ckpt.is_absolute() else PROJECT_ROOT / ckpt
        self.device = torch.device("cuda")
        self.height, self.width = self.cfg.get("height", 480), self.cfg.get("width", 832)
        initialize_infer_state(INFER_ARGS)
        # As generate.py: offloading on (its default); run.sh keeps the transformer resident
        # during the rollout, so it lives on the GPU here; encoders are offloaded by __call__.
        self.pipe = HunyuanVideo_1_5_Pipeline.create_pipeline(
            pretrained_model_name_or_path=str(self.ckpt / self.cfg.get("base", "hunyuanvideo-1.5")),
            transformer_version="480p_i2v",
            enable_offloading=True,
            enable_group_offloading=None,
            create_sr_pipeline=False,
            force_sparse_attn=False,
            transformer_dtype=torch.bfloat16,
            action_ckpt=str(self.ckpt / self.cfg.get("action_ckpt", "worldplay/ar_distilled_action_model/model.safetensors")),
        )
        self.transformer = self.pipe.transformer.to(self.device)
        self.blocks = list(self.transformer.double_blocks)
        for block in self.blocks:
            block._wmh_attention = partial(F.scaled_dot_product_attention, dropout_p=0.0, is_causal=False)
            setattr(block, QK_LAYOUT_ATTR, "bhsd")   # SDPA: [rope|prope, heads, tokens, dim]
        self._in_step = False
        self._orig_attention = hy_transformer.sequence_parallel_attention_vision
        hy_transformer.sequence_parallel_attention_vision = partial(
            _vision_attention, blocks=self.blocks, original=self._orig_attention, active=lambda: self._in_step)
        self._kv = None
        self._ctx_frames: list[int] = []
        self._key_spans: list[tuple[int, int, int]] = []
        self._chunk_idx = 0
        self._policy = None

    def set_context_policy(self, policy) -> None:
        """None: upstream's context. Otherwise `policy.select` filters it every chunk (`ctx_sources`)."""
        self._policy = policy

    # ---- session setup (upstream __call__ up to ar_rollout, then _ar_rollout_inner's text pass) ----

    def reset(self, workload, seed: int) -> None:
        self._release()
        pipe, dev = self.pipe, self.device
        n_chunks = workload.num_chunks
        latent_num = n_chunks * CHUNK_LATENTS
        pose = workload.meta.get("pose") or pose_json_from_actions(workload.chunk_actions)
        if isinstance(pose, str) and pose.endswith(".json") and not Path(pose).is_absolute():
            pose = str(PROJECT_ROOT / pose)
        viewmats, Ks, action = hy_generate.pose_to_input(pose, latent_num)
        img_path = Path(workload.init_image)
        img_path = img_path if img_path.is_absolute() else PROJECT_ROOT / img_path

        self.transformer.to(dev)   # upstream's resident rollout offloads it when done (parity test)
        captured = {}

        def capture(**kwargs):
            captured.update(kwargs)
            raise _Captured

        with mock.patch.object(pipe, "ar_rollout", capture), \
             mock.patch.object(hy_pipeline, "generate_points_in_sphere", seeded_points(seed)):
            try:
                pipe(**call_kwargs(prompt=workload.prompt, image_path=str(img_path), latent_num=latent_num,
                                   seed=seed, viewmats=viewmats, Ks=Ks, action=action,
                                   height=self.height, width=self.width))
            except _Captured:
                pass
        assert captured, "upstream __call__ returned without reaching ar_rollout"
        assert not pipe.do_classifier_free_guidance   # few_step: guidance 1.0
        self._c = captured
        self._latents = captured["latents"]
        self.points_local = pipe.points_local
        self._c2w = np.linalg.inv(viewmats.numpy())    # per latent frame, for ChunkMeta poses

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=pipe.target_dtype,
                                             enabled=pipe.autocast_enabled):
            self._kv = self.transformer(
                bi_inference=False, ar_txt_inference=True, ar_vision_inference=False,
                timestep_txt=torch.tensor([0]).to(dev).to(self._latents.dtype),
                text_states=captured["prompt_embeds"][0, None, ...],
                encoder_attention_mask=captured["prompt_mask"][0, None, ...],
                vision_states=captured["vision_states"][0, None, ...],
                mask_type=captured["task_type"],
                extra_kwargs={k: captured["extra_kwargs"][k][0, None, ...]
                              for k in ("byt5_text_states", "byt5_text_mask")},
                kv_cache=self._kv_init(), cache_txt=True)
        self.txt_kv_bytes = tensor_bytes(t for layer in self._kv for t in (layer["k_txt"], layer["v_txt"]))

        vae = pipe.vae.to(dev)
        self._feat_map = [None] * vae._cached_conv_counts["decoder"]
        self._ctx_frames: list[int] = []
        self._chunk_idx = 0

    def _kv_init(self) -> list[dict]:
        return [{"k_vision": None, "v_vision": None, "k_txt": None, "v_txt": None} for _ in self.blocks]

    # ---- per chunk (one iteration of _ar_rollout_inner's chunk loop) ----

    def step(self, actions: dict, timer) -> StepOutput:
        # `actions` were already turned into the session's camera path in reset().
        pipe, dev, c = self.pipe, self.device, self._chunk_idx
        L = CHUNK_LATENTS
        start, end = c * L, (c + 1) * L
        viewmats, Ks, action = self._c["viewmats"], self._c["Ks"], self._c["action"]
        latents, cond_latents, timesteps = self._latents, self._c["cond_latents"], self._c["timesteps"]
        task_type, dt = self._c["task_type"], pipe.target_dtype
        autocast = partial(torch.autocast, device_type="cuda", dtype=dt, enabled=pipe.autocast_enabled)
        self._in_step = True
        try:
            with torch.no_grad():
                selected = []
                if c > 0:
                    with timer.phase("retrieve"):
                        if self._policy is None or "retrieved" in getattr(self._policy, "sources", {"retrieved"}):
                            for chunk_start in range(start, end, 4):
                                selected += select_aligned_memory_frames(
                                    viewmats[0].cpu().detach().numpy(), chunk_start, memory_frames=MEMORY_FRAMES,
                                    temporal_context_size=TEMPORAL_CONTEXT, pred_latent_size=4,
                                    points_local=self.points_local, device=dev)
                            selected = [x for x in sorted(set(selected)) if x not in range(start, end)]
                        else:   # upstream's selection without its retrieved chunk, without retrieving
                            selected = [f for f in range(start) if f < L or f >= start - TEMPORAL_CONTEXT]
                        if self._policy is not None:
                            keep = set(self._policy.select(self._ctx_meta(selected, c), c))
                            selected = [f for f in selected if f // L in keep]
                    if selected:
                        self._key_spans = self._key_layout(selected, current=None)
                        with timer.phase("cache_update"), autocast():
                            ctx = torch.concat([latents[:, :, selected], cond_latents[:, :, selected]], dim=1)
                            self._kv = self.transformer(
                                bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                                hidden_states=ctx,
                                timestep=torch.full((len(selected),), STABILIZATION_LEVEL - 1, device=dev,
                                                    dtype=timesteps.dtype),
                                timestep_r=None, mask_type=task_type, return_dict=False,
                                viewmats=viewmats[:, selected].to(dev).to(dt), Ks=Ks[:, selected].to(dev).to(dt),
                                action=action[:, selected].to(dev).to(dt),
                                kv_cache=self._kv, cache_vision=True,
                                rope_temporal_size=ctx.shape[2], start_rope_start_idx=0)
                    else:   # nothing kept: the chunk sees only the text K/V, like chunk 0
                        self._kv = [{**layer, "k_vision": None, "v_vision": None} for layer in self._kv]
                    pipe.scheduler.set_timesteps(pipe.num_inference_steps, device=dev)
                self._ctx_frames = selected
                self._key_spans = self._key_layout(selected, current=c)

                with timer.phase("denoise"):
                    for t in timesteps:
                        latent_in = latents[:, :, start:end]
                        x = torch.concat([latent_in, cond_latents[:, :, start:end]], dim=1)
                        x = pipe.scheduler.scale_model_input(x, t)
                        with autocast():
                            noise_pred = self.transformer(
                                bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                                hidden_states=x, timestep=torch.full((L,), t, device=dev, dtype=timesteps.dtype),
                                timestep_r=None, mask_type=task_type, return_dict=False,
                                viewmats=viewmats[:, start:end].to(dev).to(dt), Ks=Ks[:, start:end].to(dev).to(dt),
                                action=action[:, start:end].to(dev).to(dt),
                                kv_cache=self._kv, cache_vision=False,
                                rope_temporal_size=x.shape[2] + len(selected),
                                start_rope_start_idx=len(selected))[0]
                        latent_in = pipe.scheduler.step(noise_pred, t, latent_in, return_dict=False)[0]
                        latents[:, :, start:end] = latent_in[:, :, -L:]

                with timer.phase("vae_decode"):
                    frames = self._decode(latents[:, :, start:end], first=c == 0)
        finally:
            self._in_step = False

        self._chunk_idx += 1
        return StepOutput(frames=frames, num_frames=frames.shape[0],
                          extra={"latent": latents[0, :, start:end]}, ctx=self.cached_chunks())

    def _decode(self, z, first: bool) -> np.ndarray:
        """Upstream __call__'s decode (vae.decode without tiling: one latent frame at a time with
        the causal feature cache) for this chunk's frames, then generate.py's save_video uint8."""
        pipe, vae = self.pipe, self.pipe.vae
        scale, shift = vae.config.scaling_factor, getattr(vae.config, "shift_factor", None)
        z = z / scale + shift if shift else z / scale
        outs = []
        with torch.autocast(device_type="cuda", dtype=pipe.vae_dtype, enabled=pipe.vae_autocast_enabled):
            for i in range(z.shape[2]):
                vae._conv_idx = [0]
                outs.append(vae.decoder(z[:, :, i:i + 1], feat_cache=self._feat_map, feat_idx=vae._conv_idx,
                                        first_chunk=first and i == 0))
        video = (torch.cat(outs, 2) / 2 + 0.5).clamp(0, 1).float()
        video = (video[0] * 255).clamp(0, 255).to(torch.uint8)            # [3, T, H, W]
        return video.permute(1, 2, 3, 0).cpu().numpy()

    # ---- cache interface ----

    def cached_chunks(self) -> list[ChunkMeta]:
        """The chunks whose K/V the cache holds: the context retrieved for the last step (that
        step's own chunk is never cached; the next step rebuilds the cache)."""
        return self._ctx_meta(self._ctx_frames, self._chunk_idx - 1, self._frame_kv_bytes())

    def _ctx_meta(self, frames: list[int], c: int, per_frame: int = 0) -> list[ChunkMeta]:
        """Context latent frames of chunk `c` -> one ChunkMeta per chunk, tagged with the roles it
        plays in upstream's selection (`extra["sources"]`, see "Context ablation")."""
        tokens = (self.height // 16) * (self.width // 16)
        recent = range(c - TEMPORAL_CONTEXT // CHUNK_LATENTS, c)
        out = []
        for idx in sorted({f // CHUNK_LATENTS for f in frames}):
            n = sum(1 for f in frames if f // CHUNK_LATENTS == idx)
            sources = [s for s, on in (("sink", idx == 0), ("recent", idx in recent)) if on] or ["retrieved"]
            out.append(ChunkMeta(idx=idx, num_tokens=n * tokens, nbytes=n * per_frame,
                                 pose=self._c2w[idx * CHUNK_LATENTS + CHUNK_LATENTS // 2].tolist(),
                                 is_sink=idx == 0,
                                 extra={"retrieved": sources == ["retrieved"], "sources": sources}))
        return out

    def _frame_kv_bytes(self) -> int:
        n = len(self._ctx_frames)
        return self.kv_cache_bytes() // n if n else 0

    def kv_cache_bytes(self) -> int:
        """Allocated vision K/V (RoPE + ProPE copies) of the retrieved context. The text K/V
        (`txt_kv_bytes`, computed once per session and constant) is excluded."""
        if not self._kv:
            return 0
        return tensor_bytes(t for layer in self._kv for t in (layer["k_vision"], layer["v_vision"])
                            if t is not None)

    def attention_modules(self) -> list:
        return self.blocks

    def attention_key_layout(self) -> list[tuple[int, int, int]]:
        return self._key_spans

    def _key_layout(self, frames: list[int], current: int | None) -> list[tuple[int, int, int]]:
        """Vision attention keys: text K/V (`KEY_TEXT`), the context latent frames in order, and
        in denoise (`current` = chunk idx) the chunk being generated; cache_update attends to text
        + context only."""
        n_txt = self._kv[0]["k_txt"].shape[2]
        labels = [f // CHUNK_LATENTS for f in frames] + ([current] * CHUNK_LATENTS if current is not None else [])
        tokens = (self.height // 16) * (self.width // 16)
        return [(KEY_TEXT, 0, n_txt)] + merge_spans(labels, tokens, start=n_txt)

    def phases(self) -> list[str]:
        return ["retrieve", "cache_update", "denoise", "vae_decode"]

    def _release(self) -> None:
        self._kv = self._c = self._latents = self._feat_map = None
        self._ctx_frames = []
        torch.cuda.empty_cache()

    def close(self) -> None:
        self._release()
        hy_transformer.sequence_parallel_attention_vision = self._orig_attention
        self.pipe = self.transformer = self.blocks = None
        torch.cuda.empty_cache()


def seeded_points(seed: int):
    """`generate_points_in_sphere` drawing from a CPU generator seeded with `seed`."""
    def points(n_points, radius):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return generate_points_in_sphere(n_points, radius)
    return points


def call_kwargs(*, prompt, image_path, latent_num, seed, viewmats, Ks, action, height, width) -> dict:
    """Arguments generate.py's generate_video passes to the pipeline (run.sh distilled command)."""
    return dict(enable_sr=False, prompt=prompt, aspect_ratio="16:9", num_inference_steps=4,
                sr_num_inference_steps=None, video_length=(latent_num - 1) * 4 + 1, negative_prompt="",
                seed=seed, output_type="pt", prompt_rewrite=False, return_pre_sr_video=False,
                viewmats=viewmats.unsqueeze(0), Ks=Ks.unsqueeze(0), action=action.unsqueeze(0),
                few_step=True, chunk_latent_frames=CHUNK_LATENTS, model_type="ar",
                user_height=height, user_width=width, transformer_resident_ar_rollout=True,
                reference_image=image_path)
