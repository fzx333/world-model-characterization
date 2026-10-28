"""Camera following: the rotation the generated camera actually made, recovered from the video.

Only for rotation-only sessions (no `move` in any action). A camera that only rotates relates
consecutive frames by a homography H = K M K^-1 with M = R_{t+1}^T R_t (OpenCV axes), so each
frame step's rotation comes from SIFT matches + RANSAC, and chaining them gives every frame's
orientation relative to frame 0. K is the model's commanded intrinsics scaled to the video.

Runs in the eval env (opencv + imageio, imported lazily). Validated on synthetic renders with
known rotation (tests/test_camera_track.py). Replaying a measured 453-frame LingBot path
(150 deg of yaw swing) at 464x832: max error 0.08 deg; with the render's focal length 20% off
from K's, angles are off by ~1.5% (projecting onto the nearest rotation absorbs most of it).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MIN_INLIERS = 40


def rotation_only(chunk_actions: list[dict]) -> bool:
    def moving(m):
        return (m not in ("none", None)) if isinstance(m, str) else any(m)
    return not any(moving(a.get("move", "none")) for a in chunk_actions)


def intrinsics(fx_fy_cx_cy: list[float], h: int, w: int) -> np.ndarray:
    """Model-config intrinsics, given at the resolution where (cx, cy) is the image centre,
    scaled to an h x w video."""
    fx, fy, cx, cy = fx_fy_cx_cy
    sx, sy = w / (2 * cx), h / (2 * cy)
    return np.array([[fx * sx, 0, w / 2], [0, fy * sy, h / 2], [0, 0, 1]])


def yaw_pitch(R: np.ndarray) -> tuple[float, float]:
    """Degrees, conventions as wmh/workloads/camera.py: yaw + = right, pitch + = up."""
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1)))   # OpenCV y points down
    return float(yaw), float(pitch)


def angle_between(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle (degrees) between two camera orientations."""
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class _Tracker:
    def __init__(self, K: np.ndarray, n_features: int = 3000):
        import cv2
        self.cv2, self.K, self.Kinv = cv2, K, np.linalg.inv(K)
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def features(self, rgb: np.ndarray):
        return self.sift.detectAndCompute(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2GRAY), None)

    def step(self, fa, fb) -> tuple[np.ndarray | None, int, float]:
        """Rotation from frame a's camera to frame b's (c2w delta), inliers, ortho error."""
        cv2 = self.cv2
        (ka, da), (kb, db) = fa, fb
        if da is None or db is None or len(ka) < MIN_INLIERS or len(kb) < MIN_INLIERS:
            return None, 0, float("nan")
        good = [p for p, q in (m for m in self.matcher.knnMatch(da, db, k=2) if len(m) == 2)
                if p.distance < 0.75 * q.distance]
        if len(good) < MIN_INLIERS:
            return None, len(good), float("nan")
        a = np.float32([ka[m.queryIdx].pt for m in good])
        b = np.float32([kb[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        n = int(mask.sum()) if mask is not None else 0
        if H is None or n < MIN_INLIERS:
            return None, n, float("nan")
        M = self.Kinv @ H @ self.K
        M /= np.cbrt(np.linalg.det(M))
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        return R.T, n, float(np.linalg.norm(M - R))


def track(frames, K: np.ndarray) -> tuple[np.ndarray, dict]:
    """(N, 3, 3) camera-to-frame-0 rotations for an iterable of RGB frames, plus stats.
    A frame step that can't be estimated counts as no rotation and is reported in `fails`."""
    tr = _Tracker(K)
    R = [np.eye(3)]
    inliers, errs, fails = [], [], []
    prev = None
    for t, frame in enumerate(frames):
        cur = tr.features(frame)
        if prev is not None:
            dR, n, e = tr.step(prev, cur)
            inliers.append(n)
            if dR is None:
                fails.append(t)
                dR = np.eye(3)
            else:
                errs.append(e)
            R.append(R[-1] @ dR)
        prev = cur
    stats = {"frames": len(R), "fails": fails,
             "median_inliers": float(np.median(inliers)) if inliers else 0.0,
             "median_ortho_err": float(np.median(errs)) if errs else float("nan")}
    return np.stack(R), stats


def score_run(run_dir: Path, chunk_actions: list[dict], revisit_pairs: list[tuple[int, int]],
              model_intrinsics: list[float], cmd_poses: list[list[float]] | None = None) -> dict | None:
    """eval.json["camera"] for a finished rotation-only run, else None.

    `cmd_poses` (the workload's `poses`, row-major 4x4 per chunk end) are the commanded cameras
    when given; otherwise they are integrated from `chunk_actions`.

    frame_yaw/pitch: generated camera per video frame, relative to frame 0 (degrees).
    chunk_end_frame: last video frame of each chunk (from the trace's frames_total).
    cmd_yaw/pitch:   commanded camera at each chunk's end (degrees), for comparison.
    pair_offset_deg: actual angle between the chunk-end cameras of each revisit pair.
    """
    import imageio.v3 as iio

    if not rotation_only(chunk_actions):
        return None
    run_dir = Path(run_dir)
    with open(run_dir / "trace.jsonl") as f:
        ends = [json.loads(line)["frames_total"] - 1 for line in f if line.strip()]
    h, w = iio.improps(run_dir / "video.mp4").shape[1:3]
    R, stats = track(iio.imiter(run_dir / "video.mp4"), intrinsics(model_intrinsics, h, w))
    ends = [e for e in ends if e < len(R)]
    yp = np.array([yaw_pitch(r) for r in R])
    yp[:, 0] = np.degrees(np.unwrap(np.radians(yp[:, 0])))   # cumulative yaw, past +-180
    pairs = {f"{a}->{b}": round(angle_between(R[ends[a]], R[ends[b]]), 3)
             for a, b in revisit_pairs if b < len(ends)}
    if cmd_poses:
        cmd_R = np.asarray(cmd_poses).reshape(-1, 4, 4)
    else:
        from wmh.workloads.builders import chunk_end_poses
        cmd_R = chunk_end_poses(chunk_actions)
    cmd = np.array([yaw_pitch(p[:3, :3]) for p in cmd_R])
    cmd[:, 0] = np.degrees(np.unwrap(np.radians(cmd[:, 0])))
    return {**stats, "focal_px": float(intrinsics(model_intrinsics, h, w)[0, 0]),
            "chunk_end_frame": ends,
            "frame_yaw": np.round(yp[:, 0], 3).tolist(), "frame_pitch": np.round(yp[:, 1], 3).tolist(),
            "cmd_yaw": np.round(cmd[:, 0], 3).tolist(), "cmd_pitch": np.round(cmd[:, 1], 3).tolist(),
            "pair_offset_deg": pairs}
