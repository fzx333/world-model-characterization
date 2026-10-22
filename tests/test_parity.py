"""Harness output must match the upstream inference code bit-for-bit (same seed and cache behavior).

GPU only, inside the model env (skipped elsewhere):
    sbatch --export=ALL,ENV=wm-lingbot scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_parity.py

Upstream `WanI2VFast.generate()` and the adapter share one loaded pipeline (the adapter's
attention patch falls through to upstream code for upstream's own cache dicts) and run
upstream example 03. Latents and decoded frames are compared exactly; videos are written
to runs/parity/ for a visual check.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from wmh.config import PROJECT_ROOT, resolve  # noqa: E402

EXAMPLE = PROJECT_ROOT / "third_party" / "lingbot-world" / "examples" / "03"
PROMPT = ("A serene lakeside scene with a lone tree standing in calm water, surrounded by distant "
          "snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples "
          "reflect the tree and sky, creating a tranquil, meditative atmosphere.")
SEED = 42
N_CHUNKS = 7                      # 21 latent frames = 81 video frames, upstream's default length
OUT = PROJECT_ROOT / "runs" / "parity" / "lingbot"


@pytest.fixture(scope="module")
def adapter():
    from wmh.adapters import make_adapter

    a = make_adapter(resolve("models", "lingbot"))
    a.load()
    yield a
    a.close()


def _to_uint8(video):
    """upstream save_video's conversion of a [3, T, H, W] tensor in [-1, 1]."""
    return ((video.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


def _run_upstream(adapter, local_attn_size=-1, sink_size=0):
    """upstream generate() with its own cache; returns (latents, frames)."""
    from PIL import Image

    pipe = adapter.pipe
    for block in pipe.model.blocks:
        block.self_attn.local_attn_size = local_attn_size
        block.self_attn.sink_size = sink_size
    pipe.local_attn_size, pipe.sink_size = local_attn_size, sink_size
    latents = []
    decode = pipe.vae.decode
    pipe.vae.decode = lambda zs: (latents.append(zs[0].clone()), decode(zs))[1]
    try:
        video = pipe.generate(PROMPT, Image.open(EXAMPLE / "image.jpg").convert("RGB"),
                              action_path=str(EXAMPLE), chunk_size=3, max_area=480 * 832,
                              frame_num=12 * N_CHUNKS - 3, shift=10.0, seed=SEED, offload_model=False)
    finally:
        pipe.vae.decode = decode
        for block in pipe.model.blocks:
            block.self_attn.local_attn_size, block.self_attn.sink_size = -1, 0
        pipe.local_attn_size, pipe.sink_size = -1, 0
        pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()
    return latents[0], _to_uint8(video)


def _run_adapter(adapter, policy_cfg):
    """The runner's per-chunk loop, minus the trace."""
    from wmh.core.timing import ChunkTimer
    from wmh.policies import build_policy
    from wmh.workloads.schema import Workload

    wl = Workload(name="parity_ex03", source="upstream:examples/03", init_image=str(EXAMPLE / "image.jpg"),
                  prompt=PROMPT, chunk_actions=[{}] * N_CHUNKS, meta={"camera_dir": str(EXAMPLE)})
    policy = build_policy(policy_cfg)
    adapter.reset(wl, SEED)
    timer = ChunkTimer(adapter.phases())
    latents, frames, kv_bytes = [], [], []
    for i, actions in enumerate(wl.chunk_actions):
        cached = adapter.cached_chunks()
        with timer.chunk():
            if policy.external:
                adapter.apply_policy(policy.select(cached, i))
            out = adapter.step(actions, timer)
        chunk_ms, phase_ms = timer.results()
        print(f"  chunk {i}: {chunk_ms:7.0f} ms  {phase_ms}  kv={adapter.kv_cache_bytes() / 2**30:.1f} GiB")
        latents.append(out.extra["latent"])
        frames.append(out.frames)
        kv_bytes.append(adapter.kv_cache_bytes())
    return torch.cat(latents, dim=1), np.concatenate(frames), kv_bytes


def _compare(name, ref, ours):
    from wmh.core.media import VideoWriter

    (ref_lat, ref_frames), (lat, frames) = ref, ours
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, f in (("upstream", ref_frames), ("harness", frames)):
        with VideoWriter(OUT / f"{name}_{tag}.mp4", fps=16) as vw:
            vw.append(f)
    lat_diff = (lat - ref_lat).abs().max().item()
    pix = np.abs(frames.astype(int) - ref_frames.astype(int))
    print(f"{name}: latent max|diff|={lat_diff:.3g}  pixel max|diff|={pix.max()}  "
          f"pixels differing={np.mean(pix > 0):.2%}")
    assert lat.shape == ref_lat.shape and frames.shape == ref_frames.shape
    assert lat_diff == 0
    assert pix.max() == 0


def test_lingbot_full_cache_matches_upstream(adapter):
    ref = _run_upstream(adapter)
    lat, frames, _ = _run_adapter(adapter, {"name": "native"})
    _compare("full", ref, (lat, frames))


def test_lingbot_eviction_matches_upstream_rolling_cache(adapter):
    # Upstream's rolling cache, in latent frames: 1 sink chunk + 2 recent chunks + the current one.
    ref = _run_upstream(adapter, local_attn_size=12, sink_size=3)
    lat, frames, kv_bytes = _run_adapter(adapter, {"name": "sink_window", "sink": 1, "window": 2})
    _compare("sink1_window2", ref, (lat, frames))
    assert kv_bytes[-1] == kv_bytes[3]     # capacity stops growing at 4 chunks
