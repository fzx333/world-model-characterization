import numpy as np

from wmh.core.timing import ChunkTimer
from wmh.workloads.camera import per_step_actions, trajectory


def test_timer_accumulates_and_resets():
    t = ChunkTimer(["a", "b"])
    with t.chunk():
        for _ in range(2):
            with t.phase("a"):
                pass
    chunk_ms, phase_ms = t.results()
    assert chunk_ms >= phase_ms["a"] >= 0 and set(phase_ms) == {"a"}
    with t.chunk():
        pass
    assert t.results()[1] == {}


def test_timer_phases_disabled():
    t = ChunkTimer(["a"], enabled_phases=False)
    with t.chunk():
        with t.phase("a"):
            pass
    assert t.results()[1] == {}


def test_trajectory_conventions():
    # forward moves along +z; yaw right then forward moves toward +x; pitch up looks toward -y
    fwd = trajectory([{"move": "forward"}])
    assert np.allclose(fwd[-1][:3, 3], [0, 0, 0.05], atol=1e-6)
    turned = trajectory([{"yaw": 90.0}, {"move": "forward"}])
    assert np.allclose(turned[-1][:3, 3], [0.05, 0, 0], atol=1e-6)
    up = trajectory([{"pitch": 30.0}])
    assert up[-1][1, 2] < 0


def test_out_and_back_returns_home():
    steps = per_step_actions([{"move": "forward"}, {"move": "none", "yaw": 180.0},
                              {"move": "forward"}], [8, 12, 8])
    assert len(steps) == 28
    poses = trajectory(steps)
    assert np.allclose(poses[-1][:3, 3], 0, atol=1e-5)
    assert np.allclose(poses[-1][:3, 2], [0, 0, -1], atol=1e-6)   # facing back
