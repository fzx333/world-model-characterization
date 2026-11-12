"""View overlap between camera poses: a numpy port of HY-World's retrieval measure.

Upstream `calculate_fov_overlap_similarity` (HY-World 1.5): sample points uniformly in a ball
around the current camera, keep those inside the current view, and score a historical camera
by the share of them it also sees within the ball's radius. Not symmetric: normalized by the
current view.

Used by the RQ3 phase A analysis (mass vs view overlap; it reproduces HY-World's own retrieval
choice in 1100/1100 chunks, docs/results/rq3.md) and by the `view_overlap` cache policy.
Poses are c2w 4x4 in OpenCV axes (x right, y down, z forward), as `workloads/camera.py` writes them.
"""

from __future__ import annotations

import numpy as np

FOV_DEG = (90.0, 60.0)       # LingBot 2*atan(416/416) x 2*atan(240/416); HY-World 89.4 x 58.2
POINTS_RADIUS = 8.0          # HY-World retrieval's Monte-Carlo ball and distance cut
N_POINTS = 20000


def sphere_points(n: int = N_POINTS, radius: float = POINTS_RADIUS, seed: int = 0) -> np.ndarray:
    """Uniform in a ball, like upstream `generate_points_in_sphere`."""
    rng = np.random.default_rng(seed)
    r = radius * rng.random(n) ** (1 / 3)
    phi, cos_t = 2 * np.pi * rng.random(n), 1 - 2 * rng.random(n)
    sin_t = np.sqrt(1 - cos_t ** 2)
    return np.stack([r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t], 1)


def _in_fov(vec: np.ndarray, yaw: np.ndarray, pitch: np.ndarray, fov: tuple[float, float]) -> np.ndarray:
    az = np.degrees(np.arctan2(vec[..., 0], vec[..., 2]))
    el = np.degrees(np.arctan2(vec[..., 1], np.hypot(vec[..., 0], vec[..., 2])))
    da = np.remainder(az - yaw + 180, 360) - 180
    de = np.remainder(el - pitch + 180, 360) - 180
    return (np.abs(da) < fov[0] / 2) & (np.abs(de) < fov[1] / 2)


def fov_overlap(cur: np.ndarray, hist: np.ndarray, pts: np.ndarray, fov=FOV_DEG,
                radius: float = POINTS_RADIUS) -> np.ndarray:
    """Overlap of each historical camera `hist` [n, 4, 4] with the current one `cur` [4, 4]:
    share of the points in the current view (`pts`, a ball around the current camera) that the
    historical camera also sees within `radius`. Returns [n] in [0, 1]."""
    hist = np.asarray(hist, dtype=float).reshape(-1, 4, 4)
    seen = pts[_in_fov(pts, np.zeros(1), np.zeros(1), fov)]
    rel = np.linalg.inv(cur)[None] @ hist                       # hist cameras in the current frame
    pos, fwd = rel[:, :3, 3], rel[:, :3, 2]
    yaw = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2]))
    pitch = np.degrees(np.arctan2(fwd[:, 1], np.hypot(fwd[:, 0], fwd[:, 2])))
    vec = seen[None] - pos[:, None]                             # [n, P, 3]
    ok = _in_fov(vec, yaw[:, None], pitch[:, None], fov) & (np.linalg.norm(vec, axis=-1) < radius)
    return ok.mean(1) if len(seen) else np.zeros(len(hist))


def overlap_matrix(poses: np.ndarray, pts: np.ndarray, fov=FOV_DEG) -> np.ndarray:
    """O[c, j] = overlap of chunk j's view with chunk c's (normalized by c's view)."""
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    return np.stack([fov_overlap(p, poses, pts, fov) for p in poses])
