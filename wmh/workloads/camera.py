"""Canonical actions -> camera trajectories (OpenCV c2w: x right, y down, z forward).

Follows the keyboard-to-camera convention of LingBot's act2cam utility
(third_party/lingbot-world/wan/utils/wasd_ijkl_to_c2ws.py): yaw about the world
vertical axis, pitch about the camera's own x axis, translation in the
horizontal plane along the camera's heading. Pure numpy, so builders can use it too.
"""

from __future__ import annotations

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
