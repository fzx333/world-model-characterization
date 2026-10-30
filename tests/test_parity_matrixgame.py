"""Matrix-Game 2.0: harness output must match upstream bit-for-bit (same seed and cache behavior).

GPU only, inside wm-matrixgame (skipped elsewhere; run this file on its own, since upstream's
`wan` package clashes with LingBot's):
    sbatch --export=ALL,ENV=wm-matrixgame scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_parity_matrixgame.py

Upstream's inference.py (`InteractiveGameInference.generate_videos`, with its seeded random
benchmark actions) and the adapter share one loaded pipeline and run the universal demo image
for 150 latent frames (inference.py's default length, 50 chunks). Upstream's actions are saved
and replayed through the workload's `action_file`. Decoded frames are compared exactly, and so
are the latents the VAE decoder receives (fp16, as upstream decodes them). Videos are written
to runs/parity/matrixgame/ for a visual check.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("omegaconf")   # only in wm-matrixgame
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from wmh.config import PROJECT_ROOT, resolve  # noqa: E402

UPSTREAM = PROJECT_ROOT / "third_party" / "Matrix-Game" / "Matrix-Game-2"
IMAGE = UPSTREAM / "demo_images" / "universal" / "0000.png"
SEED = 42
N_LATENT = 150                    # inference.py --num_output_frames default
N_CHUNKS = N_LATENT // 3
OUT = PROJECT_ROOT / "runs" / "parity" / "matrixgame"


@pytest.fixture(scope="module")
def adapter():
    from wmh.adapters import make_adapter

    a = make_adapter(resolve("models", "matrixgame"))
    a.load()
    yield a
    a.close()


class _Recorder(torch.nn.Module):
    """Wraps the VAE decoder to keep its inputs (each chunk's denoised latents)."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.inputs = inner, []

    def forward(self, z, *cache):
        self.inputs.append(z.clone())
        return self.inner(z, *cache)


def _set_window(adapter, frames: int) -> None:
    """Upstream's rolling-window size in latent frames (6 = the model's own)."""
    adapter.pipe.local_attn_size = frames      # buffer sizes, read when inference() allocates them
    for block in adapter.model.blocks:
        block.self_attn.max_attention_size = frames * adapter.frame_seqlen
        if block.action_model is not None:
            block.action_model.local_attn_size = frames


def _run_upstream(adapter, window_frames=6):
    """inference.py's generate_videos() on the adapter's models; returns (latents, frames, actions)."""
    import inference as upstream            # third_party/Matrix-Game/Matrix-Game-2/inference.py
    from utils.misc import set_seed

    args = SimpleNamespace(config_path=str(UPSTREAM / "configs/inference_yaml/inference_universal.yaml"),
                           img_path=str(IMAGE), output_folder=str(OUT), num_output_frames=N_LATENT,
                           seed=SEED, checkpoint_path="", pretrained_model_path=str(adapter.ckpt))
    with mock.patch.object(upstream.InteractiveGameInference, "_init_models", lambda self: None):
        game = upstream.InteractiveGameInference(args)
    game.pipeline, game.vae = adapter.pipe, adapter.vae

    captured = {}
    bench = upstream.Bench_actions_universal

    def record_actions(num_frames):
        captured["actions"] = bench(num_frames)
        return captured["actions"]

    def record_video(video, *args, **kwargs):
        captured.setdefault("frames", video.copy())

    decoder = adapter.pipe.vae_decoder
    adapter.pipe.vae_decoder = recorder = _Recorder(decoder)
    _set_window(adapter, window_frames)
    try:
        with mock.patch.object(upstream, "Bench_actions_universal", record_actions), \
             mock.patch.object(upstream, "process_video", record_video):
            set_seed(SEED)                  # as inference.py main()
            game.generate_videos()
    finally:
        adapter.pipe.vae_decoder = decoder
        _set_window(adapter, adapter.model.local_attn_size)
    latents = torch.cat(recorder.inputs, dim=1)[0].transpose(0, 1)    # [16, N_LATENT, 44, 80]
    return latents, captured["frames"], captured["actions"]


def _run_adapter(adapter, policy_cfg, actions):
    """The runner's per-chunk loop, minus the trace."""
    from wmh.core.timing import ChunkTimer
    from wmh.policies import build_policy
    from wmh.workloads.schema import Workload

    OUT.mkdir(parents=True, exist_ok=True)
    action_file = OUT / f"actions_seed{SEED}.npz"
    np.savez(action_file, **{k: v.numpy() for k, v in actions.items()})
    wl = Workload(name="parity_universal_0000", source="upstream:demo_images/universal/0000.png",
                  init_image=str(IMAGE), prompt="", chunk_actions=[{}] * N_CHUNKS,
                  meta={"action_file": str(action_file)})
    policy = build_policy(policy_cfg)
    adapter.reset(wl, SEED)
    timer = ChunkTimer(adapter.phases())
    latents, frames, kv_bytes = [], [], []
    for i, a in enumerate(wl.chunk_actions):
        cached = adapter.cached_chunks()
        with timer.chunk():
            if policy.external:
                adapter.apply_policy(policy.select(cached, i))
            out = adapter.step(a, timer)
        chunk_ms, phase_ms = timer.results()
        if i < 4 or i % 10 == 0:
            print(f"  chunk {i}: {chunk_ms:7.1f} ms  {phase_ms}  kv={adapter.kv_cache_bytes() / 2**20:.0f} MiB")
        latents.append(out.extra["latent"])
        frames.append(out.frames)
        kv_bytes.append(adapter.kv_cache_bytes())
    return torch.cat(latents, dim=1), np.concatenate(frames), kv_bytes


def _compare(name, ref, ours):
    from wmh.core.media import VideoWriter

    (ref_lat, ref_frames), (lat, frames) = ref, ours
    for tag, f in (("upstream", ref_frames), ("harness", frames)):
        with VideoWriter(OUT / f"{name}_{tag}.mp4", fps=16) as vw:
            vw.append(f)
    assert lat.shape == ref_lat.shape and frames.shape == ref_frames.shape, \
        (lat.shape, ref_lat.shape, frames.shape, ref_frames.shape)
    lat_diff = (lat.half() - ref_lat).abs().max().item()
    pix = np.abs(frames.astype(int) - ref_frames.astype(int))
    print(f"{name}: latent max|diff|={lat_diff:.3g}  pixel max|diff|={pix.max()}  "
          f"pixels differing={np.mean(pix > 0):.2%}")
    assert lat_diff == 0
    assert pix.max() == 0


def test_matrixgame_native_matches_upstream(adapter):
    ref_lat, ref_frames, actions = _run_upstream(adapter)
    lat, frames, kv_bytes = _run_adapter(adapter, {"name": "native"}, actions)
    _compare("native", (ref_lat, ref_frames), (lat, frames))
    # Native holds the previous chunk + the current one: capacity is 2 chunks from chunk 1 on.
    assert len(set(kv_bytes[1:])) == 1 and kv_bytes[1] == 2 * adapter._kv.chunk_bytes


def test_matrixgame_eviction_matches_upstream_wider_window(adapter):
    # Upstream's rolling cache widened to 9 latent frames = 2 previous chunks + the current one.
    ref_lat, ref_frames, actions = _run_upstream(adapter, window_frames=9)
    lat, frames, kv_bytes = _run_adapter(adapter, {"name": "sink_window", "sink": 0, "window": 2}, actions)
    _compare("window2", (ref_lat, ref_frames), (lat, frames))
    assert len(set(kv_bytes[2:])) == 1     # capacity stops growing at 3 chunks
