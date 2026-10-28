"""Canonical actions -> camera trajectories (OpenCV c2w: x right, y down, z forward).

Follows the keyboard-to-camera convention of LingBot's act2cam utility
(third_party/lingbot-world/wan/utils/wasd_ijkl_to_c2ws.py): yaw about the world
vertical axis, pitch about the camera's own x axis, translation in the
horizontal plane along the camera's heading. Pure numpy, so builders can use it too.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# move -> (right, forward) unit steps
MOVES = {"forward": (0, 1), "back": (0, -1), "left": (-1, 0), "right": (1, 0), "none": (0, 0)}


def _move_vec(move) -> tuple[float, float]:
    """(right, forward) from a named move or WBench's `[forward, right]` intent vector.

    Combined keys (W+D -> [1, 1]) are not normalized, as in WBench's LingBot adapter.
    """
    if isinstance(move, str):
        return MOVES[move]
    fwd, right = move
    return right, fwd


def _rot(axis: str, rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])   # y


def per_step_actions(chunk_actions: list[dict], steps_per_chunk: list[int]) -> list[dict]:
    """Spread each chunk's action over its frame steps, so the chunk realizes its full yaw/pitch."""
    out = []
    for action, n in zip(chunk_actions, steps_per_chunk, strict=True):
        step = {"move": action.get("move", "none"),
                "yaw": action.get("yaw", 0.0) / n if n else 0.0,
                "pitch": action.get("pitch", 0.0) / n if n else 0.0}
        out.extend([step] * n)
    return out


def trajectory(step_actions: list[dict], move_step: float = 0.05,
               pitch_limit_deg: float = 85.0) -> np.ndarray:
    """Integrate per-step actions into (N+1, 4, 4) c2w poses starting at identity.

    `yaw` > 0 turns right, `pitch` > 0 looks up (degrees per step).
    """
    c2w = np.eye(4)
    pitch = 0.0
    limit = np.deg2rad(pitch_limit_deg)
    poses = [c2w]
    for a in step_actions:
        d_pitch = np.deg2rad(a.get("pitch", 0.0))
        if abs(pitch + d_pitch) > limit:
            d_pitch = 0.0
        pitch += d_pitch
        R = _rot("y", np.deg2rad(a.get("yaw", 0.0))) @ c2w[:3, :3] @ _rot("x", d_pitch)

        right, fwd = _move_vec(a.get("move", "none"))
        heading = np.array([R[0, 2], 0.0, R[2, 2]])
        side = np.array([R[0, 0], 0.0, R[2, 0]])
        heading /= np.linalg.norm(heading) + 1e-6
        side /= np.linalg.norm(side) + 1e-6

        c2w = np.eye(4)
        c2w[:3, :3] = R
        c2w[:3, 3] = poses[-1][:3, 3] + move_step * (fwd * heading + right * side)
        poses.append(c2w)
    return np.stack(poses)


def load_camera_dir(meta: dict, root: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-video-frame (N, 4, 4) c2w and (N, 4) fx fy cx cy from `meta["camera_dir"]`
    (upstream's poses.npy + intrinsics.npy), with the workload's camera transforms applied:

    - `camera_rotation_only`: drop translation, so the session is a pure rotation the
      camera scorer can track (wmh/eval/camera.py).
    - `camera_mirror`: left-right mirror (conjugate by diag(-1, 1, 1)), to go with a
      mirrored start image. cx is kept: upstream's is within 0.5 px of the image centre.
    """
    cam_dir = Path(meta["camera_dir"])
    if not cam_dir.is_absolute() and root is not None:
        cam_dir = root / cam_dir
    # Arrays keep their stored dtype: with no transforms, LingBot gets exactly upstream's input.
    c2ws = np.load(cam_dir / "poses.npy")
    Ks = np.load(cam_dir / "intrinsics.npy")
    if meta.get("camera_rotation_only"):
        c2ws = c2ws.copy()
        c2ws[:, :3, 3] = 0
    if meta.get("camera_mirror"):
        S = np.diag([-1, 1, 1, 1]).astype(c2ws.dtype)
        c2ws = S @ c2ws @ S
    return c2ws, Ks
