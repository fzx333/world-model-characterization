from wmh.core.trace import ChunkRecord, TraceWriter, read_trace
import numpy as np
import pytest

from wmh.workloads.builders import (chunk_end_poses, inverse_action, loop, mirror_action, out_and_back,
                                     pose_revisit_pairs, repeat, turn_swing)
from wmh.workloads.schema import Workload


def _base():
    return Workload(name="case", source="wbench:case", init_image="img.png", prompt="p",
                    chunk_actions=[{"move": "forward", "yaw": 0.0, "pitch": 0.0},
                                   {"move": "none", "yaw": 15.0, "pitch": 0.0}])


def test_trace_roundtrip(tmp_path):
    rec = ChunkRecord(chunk_idx=0, frames_total=16, ctx_chunks_attended=1, ctx_tokens=100,
                      kv_bytes=1, mem_alloc_bytes=2, mem_reserved_bytes=3, mem_peak_bytes=4,
                      t_chunk_ms=5.0, phase_ms={"denoise": 4.0})
    with TraceWriter(tmp_path / "trace.jsonl", "run") as tw:
        tw.write(rec)
        tw.write(rec)
    rows = read_trace(tmp_path / "trace.jsonl")
    assert len(rows) == 2 and rows[0]["run_id"] == "run" and rows[0]["phase_ms"]["denoise"] == 4.0


def test_workload_roundtrip(tmp_path):
    w = _base()
    w.revisit_pairs = [(1, 5)]
    w.save(tmp_path / "w.json")
    assert Workload.load(tmp_path / "w.json") == w


def test_repeat():
    w = repeat(_base(), 5)
    assert w.num_chunks == 5
    assert [a["move"] for a in w.chunk_actions] == ["forward", "none", "forward", "none", "forward"]


def _nav(*actions):
    return Workload(name="nav", source="wbench:case", init_image="img.png", prompt="p",
                    chunk_actions=list(actions))


FWD = {"move": [1, 0], "yaw": 0.0, "pitch": 0.0}
LEFT = {"move": [0, 0], "yaw": -36.0, "pitch": 0.0}
RIGHT = {"move": [0, 0], "yaw": 36.0, "pitch": 0.0}
BACK = {"move": [-1, 0], "yaw": 0.0, "pitch": 0.0}


def test_chunk_end_poses_units():
    poses = chunk_end_poses([FWD, FWD, RIGHT])
    assert poses.shape == (3, 4, 4)
    np.testing.assert_allclose(poses[1][:3, 3], [0, 0, 2], atol=1e-5)   # z forward, 1 unit/chunk
    np.testing.assert_allclose(poses[2][:3, 3], poses[1][:3, 3])        # turning doesn't move


def test_inverse_action():
    assert inverse_action({"move": "forward", "yaw": 3.0, "pitch": -1.0}) == \
        {"move": "back", "yaw": -3.0, "pitch": 1.0}
    assert inverse_action({"move": [1, -1], "yaw": 0.0})["move"] == [-1, 1]


def test_pose_revisit_pairs_respects_min_gap():
    poses = chunk_end_poses([FWD, BACK, FWD, BACK])   # ends at z = 1, 0, 1, 0
    assert pose_revisit_pairs(poses, min_gap=2) == [(0, 2), (1, 3)]
    assert pose_revisit_pairs(poses, min_gap=3) == []


def test_out_and_back_retraces_to_start():
    w = out_and_back(_nav(FWD, LEFT, FWD), revisit_at=[3, 5])
    assert w.num_chunks == 1 + 2 * 3 + 2 * 5
    assert w.chunk_actions[0] == {"move": [0, 0], "yaw": 0.0, "pitch": 0.0}   # still first chunk
    poses = np.array(w.poses).reshape(-1, 4, 4)
    np.testing.assert_allclose(poses[6], np.eye(4), atol=1e-5)    # back at start after leg 1
    np.testing.assert_allclose(poses[-1], np.eye(4), atol=1e-5)   # and after leg 2
    pairs = set(w.revisit_pairs)
    assert {(0, 6), (0, 16), (6, 16)} <= pairs   # every return to the start pairs up
    assert (1, 5) in pairs                       # out chunk 1 <-> its retrace in leg 1
    assert all(b - a >= 2 for a, b in pairs)
    assert w.revisit_chunks() <= set(range(w.num_chunks))


def test_loop_pairs_and_cycling():
    w = loop(_nav(LEFT, LEFT, RIGHT, RIGHT))
    assert w.num_chunks == 5 and (0, 4) in w.revisit_pairs and (1, 3) in w.revisit_pairs
    w = loop(_nav(LEFT, LEFT, RIGHT, RIGHT), n_chunks=9)
    assert w.num_chunks == 9 and (0, 8) in w.revisit_pairs and (4, 8) in w.revisit_pairs


def test_loop_rejects_open_path():
    with pytest.raises(ValueError, match="never revisits"):
        loop(_nav(FWD, FWD, LEFT))


def test_workload_with_poses_roundtrip(tmp_path):
    w = loop(_nav(LEFT, RIGHT))
    w.save(tmp_path / "w.json")
    assert Workload.load(tmp_path / "w.json") == w


def test_turn_swing():
    w = turn_swing(_base(), first="right", swing_deg=30, chunks_per_swing=3, laps=2)
    yaws = [a["yaw"] for a in w.chunk_actions]
    assert yaws == [0.0] + [10.0] * 3 + [-10.0] * 3 + [10.0] * 3 + [-10.0] * 3
    assert all(a["move"] == [0, 0] for a in w.chunk_actions)
    assert (0, 6) in w.revisit_pairs and (3, 9) in w.revisit_pairs and (2, 4) in w.revisit_pairs
    w = turn_swing(_base(), first="left", swing_deg=30, chunks_per_swing=3, laps=1, pause=2)
    assert [a["yaw"] for a in w.chunk_actions] == [0.0] + [-10.0] * 3 + [0.0] * 2 + [10.0] * 3
    assert w.meta["pause"] == 2 and (0, 8) in w.revisit_pairs


def test_mirror_action():
    assert mirror_action({"move": [1, 1], "yaw": 5.0, "pitch": 2.0}) == {"move": [1, -1], "yaw": -5.0, "pitch": 2.0}
    assert mirror_action({"move": "left", "yaw": 0.0})["move"] == "right"
    # Mirroring flips the path's sideways component and its heading.
    a, b = (chunk_end_poses([x]) for x in ({"move": [1, 1], "yaw": 20.0}, mirror_action({"move": [1, 1], "yaw": 20.0})))
    assert np.allclose(a[-1, :3, 3] * [-1, 1, 1], b[-1, :3, 3])


def _camera_dir(tmp_path, yaw_per_frame, n_frames=33):
    """An upstream-format camera dir: yaw at a constant rate while moving forward."""
    from wmh.workloads.camera import trajectory
    steps = [{"move": "forward", "yaw": yaw_per_frame, "pitch": 0.0}] * (n_frames - 1)
    np.save(tmp_path / "poses.npy", trajectory(steps).astype(np.float32))
    np.save(tmp_path / "intrinsics.npy", np.tile(np.float32([415.5, 415.7, 415.8, 239.8]), (n_frames, 1)))
    return tmp_path


def test_load_camera_dir_untransformed_is_upstream_input(tmp_path):
    from wmh.workloads.camera import load_camera_dir
    d = _camera_dir(tmp_path, 1.0)
    c2ws, Ks = load_camera_dir({"camera_dir": str(d)})
    assert c2ws.dtype == np.float32 and np.array_equal(c2ws, np.load(d / "poses.npy"))
    mirrored, _ = load_camera_dir({"camera_dir": str(d), "camera_mirror": True, "camera_rotation_only": True})
    assert np.all(mirrored[:, :3, 3] == 0)
    assert np.allclose(mirrored[-1, 0, 2], -c2ws[-1, 0, 2])            # heading turns the other way


def test_upstream_camera(tmp_path):
    from wmh.workloads.builders import upstream_camera
    d = _camera_dir(tmp_path, 1.0)                                       # 33 frames: 9 + 12 + 12
    base = Workload(name="ex", source="ex", init_image="i.jpg", prompt="p", chunk_actions=[],
                    meta={"camera_dir": str(d)})
    w = upstream_camera(base)
    assert w.num_chunks == 3 and w.meta["chunk_end_frame"] == [8, 20, 32]
    assert [a["yaw"] for a in w.chunk_actions] == pytest.approx([8.0, 12.0, 12.0], abs=1e-3)
    assert all(a["move"] == [0, 0] for a in w.chunk_actions)
    assert np.allclose(np.reshape(w.poses, (-1, 4, 4))[:, :3, 3], 0)
    assert w.meta["camera_rotation_only"] and not w.meta["camera_mirror"]
    assert w.meta["intrinsics"] == pytest.approx([415.5, 415.7, 415.8, 239.8], abs=1e-3)
    m = upstream_camera(Workload(**{**base.__dict__, "meta": {**base.meta, "mirrored": True}}))
    assert [a["yaw"] for a in m.chunk_actions] == pytest.approx([-8.0, -12.0, -12.0], abs=1e-3)
    with pytest.raises(AssertionError):
        upstream_camera(base, n_chunks=4)
