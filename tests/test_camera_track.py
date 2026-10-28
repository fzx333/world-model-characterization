"""wmh/eval/camera.py against synthetic video with known camera rotation.

Frames are perspective renders of a textured sphere (a camera that only rotates sees exactly
this), encoded to mp4 like a real run, so the test covers codec loss too.
"""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
iio = pytest.importorskip("imageio.v3")

from wmh.eval import camera  # noqa: E402
from wmh.workloads.camera import per_step_actions, trajectory  # noqa: E402

H, W = 240, 416                              # multiples of 16, so ffmpeg doesn't resize
INTRINSICS = [208.0, 208.0, 208.0, 120.0]   # 90 deg horizontal FOV, principal point centred


def _sphere_texture(seed=0, h=1024, w=2048):
    """Multi-scale blurred noise: lots of SIFT-friendly structure, no repeats."""
    rng = np.random.default_rng(seed)
    tex = np.zeros((h, w), np.float32)
    for sigma, amp in [(1, 0.6), (3, 1.0), (9, 1.0), (27, 0.8)]:
        tex += amp * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma) * sigma
    tex = (tex - tex.min()) / np.ptp(tex)
    return cv2.cvtColor((tex * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def _render(tex, c2w, K):
    """Perspective view of an equirectangular texture for camera rotation c2w (OpenCV axes)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    rays = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ c2w[:3, :3].T
    lon = np.arctan2(rays[..., 0], rays[..., 2])
    lat = np.arcsin(rays[..., 1] / np.linalg.norm(rays, axis=-1))
    th, tw = tex.shape[:2]
    mx = ((lon / (2 * np.pi) + 0.5) * tw).astype(np.float32)
    my = ((lat / np.pi + 0.5) * th).astype(np.float32)
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _fake_run(tmp_path, chunk_actions, gains=(1.0, 1.0)):
    """Video whose camera turns left at gains[0] and right at gains[1] times the command."""
    # As LingBot: chunk 0 is 9 frames but 8 steps from the start pose, later chunks 12 and 12.
    steps = [8] + [12] * (len(chunk_actions) - 1)
    frame_actions = per_step_actions(chunk_actions, steps)
    actual = [{**a, "yaw": a["yaw"] * (gains[0] if a["yaw"] < 0 else gains[1])} for a in frame_actions]
    c2ws = trajectory(actual)                    # one pose per frame
    K = camera.intrinsics(INTRINSICS, H, W)
    tex = _sphere_texture()
    iio.imwrite(tmp_path / "video.mp4", np.stack([_render(tex, c, K) for c in c2ws]), fps=16)
    with open(tmp_path / "trace.jsonl", "w") as f:
        for total in np.cumsum(steps) + 1:
            f.write(json.dumps({"frames_total": int(total)}) + "\n")
    return c2ws, np.cumsum(steps)


def test_recovers_asymmetric_turns(tmp_path):
    left, right = {"move": [0, 0], "yaw": -7.2, "pitch": 0.0}, {"move": [0, 0], "yaw": 7.2, "pitch": 0.0}
    actions = [{"move": [0, 0], "yaw": 0.0, "pitch": 0.0}] + [left] * 3 + [right] * 3
    truth, ends = _fake_run(tmp_path, actions, gains=(0.8, 1.3))
    out = camera.score_run(tmp_path, actions, [(0, 6)], INTRINSICS)
    assert out["fails"] == [] and out["median_inliers"] > 100
    assert out["chunk_end_frame"] == ends.tolist()
    est = np.array(out["frame_yaw"])
    true_yaw = np.array([camera.yaw_pitch(c[:3, :3])[0] for c in truth])
    assert np.abs(est - true_yaw).max() < 0.3                    # degrees, over 6 chunks
    assert est[ends[3]] == pytest.approx(-0.8 * 21.6, abs=0.3)    # left leg at 0.8x
    assert est[ends[6]] - est[ends[3]] == pytest.approx(1.3 * 21.6, abs=0.3)
    assert out["pair_offset_deg"]["0->6"] == pytest.approx(0.5 * 21.6, abs=0.3)


def test_recovers_pitch(tmp_path):
    up = {"move": [0, 0], "yaw": 0.0, "pitch": 3.6}
    actions = [{"move": [0, 0], "yaw": 0.0, "pitch": 0.0}] + [up] * 3
    _fake_run(tmp_path, actions)
    out = camera.score_run(tmp_path, actions, [], INTRINSICS)
    assert out["frame_pitch"][-1] == pytest.approx(10.8, abs=0.3)
    assert abs(out["frame_yaw"][-1]) < 0.3


def test_skips_sessions_that_translate(tmp_path):
    actions = [{"move": [1, 0], "yaw": 0.0, "pitch": 0.0}]
    assert camera.score_run(tmp_path, actions, [], INTRINSICS) is None
    assert camera.rotation_only([{"move": "none", "yaw": 3.0}]) and not camera.rotation_only([{"move": "left"}])


def test_cumulative_yaw_past_180_and_commanded_poses(tmp_path):
    right = {"move": [0, 0], "yaw": 30.0, "pitch": 0.0}
    actions = [{"move": [0, 0], "yaw": 0.0, "pitch": 0.0}] + [right] * 8      # 240 deg
    truth, ends = _fake_run(tmp_path, actions)
    cmd_poses = [c.reshape(-1).tolist() for c in truth[ends]]                # as a workload's `poses`
    out = camera.score_run(tmp_path, actions, [], INTRINSICS, cmd_poses=cmd_poses)
    assert out["cmd_yaw"][-1] == pytest.approx(240.0, abs=1e-3)
    assert out["frame_yaw"][ends[-1]] == pytest.approx(240.0, abs=1.0)
