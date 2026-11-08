"""HY-World 1.5: harness output must match upstream bit-for-bit (same seed, native memory).

GPU only, inside wm-hyworld (skipped elsewhere; run this file on its own):
    sbatch --export=ALL,ENV=wm-hyworld scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_parity_hyworld.py

Upstream's hyvideo/generate.py `generate_video` (run.sh's distilled command: ar model, 4 steps,
480x832, its example image and prompt) and the adapter share one loaded pipeline
(`create_pipeline` is patched to return the adapter's). The camera path is an upstream pose
string of 32 chunks that walks, turns away and back, retreats and strafes, so retrieval picks
older chunks for many of them; the adapter replays it through the workload's `meta.pose`.
Compared exactly: the latents upstream's `ar_rollout` returns vs the adapter's, and the uint8
frames (upstream's `save_video` conversion of its decoded video) vs the adapter's streamed decode.
Videos go to runs/parity/hyworld/ for a visual check.

The `ctx_sources` context ablation is checked against the same native run: with every source on it
must be native bit-for-bit; each other combination must attend to exactly native's context minus the
chunks whose roles it drops (retrieval depends only on the camera path, so the retrieved chunk is the
same), and be bit-identical to native up to the first chunk whose context differs.
"""

import importlib.util
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("loguru")   # only in wm-hyworld
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from wmh.config import PROJECT_ROOT, resolve  # noqa: E402

UPSTREAM = PROJECT_ROOT / "third_party" / "HY-World"
IMAGE = UPSTREAM / "assets" / "img" / "test.png"
PROMPT = ("A paved pathway leads towards a stone arch bridge spanning a calm body of water.  Lush green trees and "
          "foliage line the path and the far bank of the water. A traditional-style pavilion with a tiered, "
          "reddish-brown roof sits on the far shore. The water reflects the surrounding greenery and the sky.  "
          "The scene is bathed in soft, natural light, creating a tranquil and serene atmosphere. The pathway is "
          "composed of large, rectangular stones, and the bridge is constructed of light gray stone.  The overall "
          "composition emphasizes the peaceful and harmonious nature of the landscape.")   # run.sh PROMPT
SEED = 1                                                                                # run.sh SEED
POSE = "w-15, right-16, left-16, s-16, a-16, d-16, up-8, down-8, left-16"   # 1 + 127 latents
N_CHUNKS = 32
OUT = PROJECT_ROOT / "runs" / "parity" / "hyworld"


@pytest.fixture(scope="module")
def adapter():
    from wmh.adapters import make_adapter

    a = make_adapter(resolve("models", "hyworld"))
    a.load()
    yield a
    a.close()


def _run_upstream(adapter):
    """generate.py's generate_video() on the adapter's pipeline; returns (latents, frames)."""
    import hyvideo.generate as upstream
    from hyvideo.pipelines import worldplay_video_pipeline as hy_pipeline
    from wmh.adapters.hyworld import seeded_points

    args = SimpleNamespace(
        prompt=PROMPT, image_path=str(IMAGE), resolution="480p", aspect_ratio="16:9",
        video_length=(N_CHUNKS * 4 - 1) * 4 + 1, seed=SEED, rewrite=False, sr=False, save_pre_sr_video=True,
        pose=POSE, output_path=str(OUT / "upstream"), model_path="", action_ckpt="", few_step=True,
        num_inference_steps=4, model_type="ar", negative_prompt="", dtype="bf16", offloading=True,
        group_offloading=None, width=832, height=480, with_ui=False, transformer_resident_ar_rollout=True,
        use_sageattn=False, sage_blocks_range="0-53", enable_torch_compile=False, use_fp8_gemm=False,
        quant_type="fp8-per-block", include_patterns="double_blocks", use_vae_parallel=False)
    pipe, captured = adapter.pipe, {}
    rollout = pipe.ar_rollout

    def record_rollout(**kwargs):
        captured["latents"] = rollout(**kwargs).clone()
        return captured["latents"]

    def record_video(video, path):
        if video.ndim == 5:
            video = video[0]
        captured["frames"] = (video * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()

    with mock.patch.object(upstream.HunyuanVideo_1_5_Pipeline, "create_pipeline", lambda *a, **k: pipe), \
         mock.patch.object(pipe, "ar_rollout", record_rollout), \
         mock.patch.object(upstream, "save_video", record_video), \
         mock.patch.object(hy_pipeline, "generate_points_in_sphere", seeded_points(SEED)):
        upstream.generate_video(args)
    return captured["latents"][0], captured["frames"]


@pytest.fixture(scope="module")
def native_run(adapter):
    return _run_adapter(adapter)


def _run_adapter(adapter, policy=None, n_steps=N_CHUNKS):
    """The runner's per-chunk loop, minus the trace (first `n_steps` chunks of the session)."""
    from wmh.core.timing import ChunkTimer
    from wmh.workloads.schema import Workload

    wl = Workload(name="parity_hyworld_test", source="upstream:assets/img/test.png", init_image=str(IMAGE),
                  prompt=PROMPT, chunk_actions=[{}] * N_CHUNKS, meta={"pose": POSE})
    adapter.reset(wl, SEED)
    adapter.set_context_policy(policy)
    timer = ChunkTimer(adapter.phases())
    latents, frames, kv_bytes, ctx = [], [], [], []
    for i, a in enumerate(wl.chunk_actions[:n_steps]):
        with timer.chunk():
            out = adapter.step(a, timer)
        chunk_ms, phase_ms = timer.results()
        if i < 3 or i % 4 == 0:
            print(f"  chunk {i}: {chunk_ms:7.1f} ms  {phase_ms}  kv={adapter.kv_cache_bytes() / 2**30:.2f} GiB  "
                  f"ctx={[c.idx for c in out.ctx]}")
        latents.append(out.extra["latent"].clone())
        frames.append(out.frames)
        kv_bytes.append(adapter.kv_cache_bytes())
        ctx.append(out.ctx)
    print(f"  text K/V: {adapter.txt_kv_bytes / 2**20:.0f} MiB")
    return torch.cat(latents, dim=1), np.concatenate(frames), kv_bytes, ctx


def test_hyworld_native_matches_upstream(adapter, native_run):
    from wmh.core.media import VideoWriter

    ref_lat, ref_frames = _run_upstream(adapter)
    lat, frames, kv_bytes, ctx = native_run
    for tag, f in (("upstream", ref_frames), ("harness", frames)):
        with VideoWriter(OUT / f"native_{tag}.mp4", fps=24) as vw:
            vw.append(f)
    assert lat.shape == ref_lat.shape and frames.shape == ref_frames.shape, \
        (lat.shape, ref_lat.shape, frames.shape, ref_frames.shape)
    lat_diff = (lat.float() - ref_lat.float()).abs().max().item()
    pix = np.abs(frames.astype(int) - ref_frames.astype(int))
    print(f"native: latent max|diff|={lat_diff:.3g}  pixel max|diff|={pix.max()}  pixels differing={np.mean(pix > 0):.2%}")
    assert lat_diff == 0
    assert pix.max() == 0

    # Memory is bounded at 20 latent frames (5 chunks) from chunk 5 on, and retrieval
    # brought back older chunks (not chunk 0, not the 3 most recent) at least once.
    assert len(set(kv_bytes[5:])) == 1 and len(ctx[5]) == 5
    assert any(c.extra["retrieved"] for chunk_ctx in ctx[6:] for c in chunk_ctx)


def test_canonical_actions_match_wbench_mapping():
    """Canonical chunk actions -> poses equals WBench's HY-WorldPlay navigation_to_poses with one
    4-latent chunk per action."""
    from wmh.adapters.hyworld import pose_json_from_actions
    from wmh.workloads.camera import _move_vec

    spec = importlib.util.spec_from_file_location(
        "wbench_hy_nav", PROJECT_ROOT / "third_party/WBench/examples/hy_worldplay/navigation_to_poses.py")
    nav = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nav)

    actions = [{"move": [1, 0], "yaw": 0.0, "pitch": 0.0}, {"move": [0, -1], "yaw": 0.6, "pitch": 0.0},
               {"move": "none", "yaw": -2.0, "pitch": 0.3}, {"move": [1, 1], "yaw": 0.0, "pitch": -0.3},
               {"move": "back", "yaw": 0.0, "pitch": 0.0}, {"move": "none", "yaw": 0.0, "pitch": 0.0}]
    navigation = {}
    for i, a in enumerate(actions):
        right, fwd = _move_vec(a["move"])
        navigation[str(i)] = {"move": [fwd, right], "yaw": a["yaw"], "pitch": a["pitch"]}
    chunk_length = {str(i): 4 / nav.LATENT_RATE + 1e-9 for i in range(len(actions))}   # 4 latents each
    ref, _, latent_num = nav.navigation_to_poses(navigation, chunk_length)
    ours = pose_json_from_actions(actions)
    assert latent_num == 4 * len(actions) == len(ours)
    for k in ref:
        np.testing.assert_allclose(ours[k]["extrinsic"], ref[k]["extrinsic"], atol=1e-12)
        assert ours[k]["K"] == ref[k]["K"]


def _policy(sink, recent, retrieved):
    from wmh.policies import build_policy
    return build_policy({"name": "ctx_sources", "sink": sink, "recent": recent, "retrieved": retrieved})


def test_ctx_sources_all_on_is_native(adapter, native_run):
    lat, frames, kv_bytes, ctx = _run_adapter(adapter, _policy(1, 1, 1))
    ref_lat, ref_frames, ref_kv, ref_ctx = native_run
    assert (lat.float() - ref_lat.float()).abs().max().item() == 0
    assert np.array_equal(frames, ref_frames)
    assert kv_bytes == ref_kv
    assert [[c.idx for c in x] for x in ctx] == [[c.idx for c in x] for x in ref_ctx]


ABLATIONS = [(1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 0, 0)]
N_ABLATION = 12   # retrieval picks older chunks from chunk 6 on


@pytest.mark.parametrize("sources", ABLATIONS, ids=lambda s: "sink{}-recent{}-retrieved{}".format(*s))
def test_ctx_sources_ablation_context(adapter, native_run, sources):
    policy = _policy(*sources)
    lat, frames, kv_bytes, ctx = _run_adapter(adapter, policy, n_steps=N_ABLATION)
    ref_lat, ref_frames, _, ref_ctx = native_run
    want = [[c.idx for c in x if policy.sources & set(c.extra["sources"])] for x in ref_ctx[:N_ABLATION]]
    got = [[c.idx for c in x] for x in ctx]
    assert got == want, (got, want)
    for x, kv in zip(ctx, kv_bytes):
        assert (kv == 0) == (not x)                      # empty context: no vision K/V at all
    first_diff = next(i for i, (g, r) in enumerate(zip(got, ref_ctx)) if g != [c.idx for c in r])
    L = 4                                                # latent frames per chunk
    n_same = first_diff * L
    assert (lat[:, :n_same].float() - ref_lat[:, :n_same].float()).abs().max().item() == 0
    print(f"{policy.sources}: same as native through chunk {first_diff - 1}, "
          f"ctx sizes {[len(g) for g in got]}")
