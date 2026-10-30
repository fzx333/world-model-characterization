"""Turn base WBench cases into the session shapes each RQ needs.

Revisit workloads (`loop`, `out_and_back`) get their `revisit_pairs` from poses: the
canonical actions are integrated into each chunk's nominal end pose (camera after the
chunk's last frame), and two chunks are a pair when their end poses match. Pairing on
the *last* frame keeps this model-independent: whatever a model's frames per chunk, a
chunk's last frame sits at its end pose. Revisit LPIPS compares those last frames.

Both builders start with one still chunk. Actions are per chunk but translation is per
frame, and some models' first chunk is shorter (LingBot: 9 frames, then 12), so a moving
first chunk would travel a different distance than the chunk that retraces it.
"""

from __future__ import annotations

import itertools

import numpy as np

from wmh.config import PROJECT_ROOT
from wmh.workloads.camera import per_step_actions, trajectory
from wmh.workloads.schema import Workload

STILL = {"move": [0, 0], "yaw": 0.0, "pitch": 0.0}
_INVERSE_MOVE = {"forward": "back", "back": "forward", "left": "right", "right": "left",
                 "none": "none"}


def repeat(base: Workload, n_chunks: int, name: str | None = None) -> Workload:
    """RQ1: cycle the base action sequence until the session is `n_chunks` long."""
    actions = list(itertools.islice(itertools.cycle(base.chunk_actions), n_chunks))
    return Workload(
        name=name or f"{base.name}_x{n_chunks}",
        source=base.source,
        init_image=base.init_image,
        prompt=base.prompt,
        chunk_actions=actions,
        meta={"builder": "repeat", "base": base.name, "n_chunks": n_chunks},
    )


def chunk_end_poses(chunk_actions: list[dict], steps_per_chunk: int = 12) -> np.ndarray:
    """(C, 4, 4) nominal c2w after each chunk; one chunk of pure forward motion = 1 unit."""
    steps = per_step_actions(chunk_actions, [steps_per_chunk] * len(chunk_actions))
    poses = trajectory(steps, move_step=1.0 / steps_per_chunk)
    return poses[steps_per_chunk::steps_per_chunk]


def pose_revisit_pairs(poses: np.ndarray, min_gap: int = 2, pos_tol: float = 0.05,
                       rot_tol_deg: float = 2.0) -> list[tuple[int, int]]:
    """All (a, b), a < b, b - a >= min_gap, whose poses match within the tolerances."""
    pos = poses[:, :3, 3]
    rot = poses[:, :3, :3]
    d_pos = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    # rotation angle of R_a^T R_b from its trace
    tr = np.einsum("aji,bji->ab", rot, rot)
    d_rot = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)))
    a, b = np.nonzero((d_pos <= pos_tol) & (d_rot <= rot_tol_deg))
    return [(int(i), int(j)) for i, j in zip(a, b) if j - i >= min_gap]


def inverse_action(action: dict) -> dict:
    """The action that undoes `action`: opposite move, negated yaw and pitch.

    Exact for pure moves and pure turns; a chunk that moves and turns at once is only
    approximately undone (translation follows the heading mid-turn), so pose matching,
    not the construction, decides which chunks count as revisits.
    """
    move = action.get("move", "none")
    move = _INVERSE_MOVE[move] if isinstance(move, str) else [-move[0], -move[1]]
    return {"move": move, "yaw": -action.get("yaw", 0.0), "pitch": -action.get("pitch", 0.0)}


def _revisit_workload(base: Workload, actions: list[dict], name: str, min_gap: int,
                      meta: dict) -> Workload:
    poses = chunk_end_poses(actions)
    pairs = pose_revisit_pairs(poses, min_gap=min_gap)
    if not pairs:
        raise ValueError(f"{name}: trajectory never revisits a pose (base {base.name})")
    return Workload(
        name=name,
        source=base.source,
        init_image=base.init_image,
        prompt=base.prompt,
        chunk_actions=actions,
        poses=[p.reshape(-1).round(6).tolist() for p in poses],
        revisit_pairs=pairs,
        meta={"base": base.name, "min_gap": min_gap, **meta,
              "poses_note": "nominal c2w after each chunk, row-major 4x4; 1 unit = 1 chunk forward"},
    )


def loop(base: Workload, name: str | None = None, n_chunks: int | None = None,
         min_gap: int = 2) -> Workload:
    """RQ2: a navigation case whose trajectory closes a loop; revisit_pairs from poses.

    `n_chunks` cycles the base actions to that length (one still chunk included), so a
    closed path is walked several times and later laps revisit earlier ones.
    """
    actions = list(base.chunk_actions)
    if n_chunks is not None:
        actions = list(itertools.islice(itertools.cycle(actions), n_chunks - 1))
    return _revisit_workload(base, [dict(STILL)] + actions, name or f"{base.name}_loop",
                             min_gap, {"builder": "loop", "n_chunks": n_chunks})


def out_and_back(base: Workload, revisit_at: list[int], name: str | None = None,
                 min_gap: int = 2) -> Workload:
    """Revisit test: go out for k chunks and retrace the inverse path, for each k in `revisit_at` (e.g. 20, 100).

    Legs run in order, each starting where the previous one returned (the start pose).
    Every leg's out path is the base actions cycled to k chunks, so later legs also
    revisit earlier ones. The longest revisit gap in a leg is 2k chunks.
    """
    actions = [dict(STILL)]
    for k in revisit_at:
        out = list(itertools.islice(itertools.cycle(base.chunk_actions), k))
        actions += out + [inverse_action(a) for a in reversed(out)]
    return _revisit_workload(base, actions, name or f"{base.name}_oab",
                             min_gap, {"builder": "out_and_back", "revisit_at": list(revisit_at)})


def turn_swing(base: Workload, first: str = "left", swing_deg: float = 72.0, chunks_per_swing: int = 10,
               laps: int = 2, pause: int = 0, name: str | None = None, min_gap: int = 2) -> Workload:
    """Camera-following test: in place, turn `swing_deg` one way over `chunks_per_swing` chunks,
    then back, `laps` times, with `pause` still chunks between consecutive legs. Only the base's
    image and prompt are used. Rotation-only, so the generated camera can be tracked from the
    video (wmh/eval/camera.py)."""
    sign = {"left": -1.0, "right": 1.0}[first]
    step = sign * swing_deg / chunks_per_swing
    swing = [{"move": [0, 0], "yaw": step, "pitch": 0.0}] * chunks_per_swing
    legs = [swing, [inverse_action(a) for a in swing]] * laps
    actions = [dict(STILL)]
    for i, leg in enumerate(legs):
        actions += [dict(STILL) for _ in range(pause if i else 0)] + [dict(a) for a in leg]
    return _revisit_workload(base, actions, name or f"{base.name}_swing_{first}", min_gap,
                             {"builder": "turn_swing", "first": first, "swing_deg": swing_deg,
                              "chunks_per_swing": chunks_per_swing, "laps": laps, "pause": pause})


def upstream_camera(base: Workload, n_chunks: int | None = None, frames_first: int = 9,
                    frames_per_chunk: int = 12, name: str | None = None, min_gap: int = 2) -> Workload:
    """Camera-following test on an upstream example's own camera path (`base.meta.camera_dir`,
    see wmh/workloads/upstream_examples.py), replayed rotation-only so the generated camera can
    be tracked; mirrored too if the base was (`build_workloads.py` `mirror: true`).

    The path is per video frame, so chunk boundaries depend on the model's frame layout
    (defaults: LingBot, 9 frames then 12). `n_chunks` defaults to as many as the path covers.
    chunk_actions are the yaw/pitch between chunk ends (informational: the adapter replays
    the per-frame path); `poses` are the commanded chunk-end cameras the scorer compares with.
    """
    from wmh.eval.camera import yaw_pitch   # numpy-only at import
    from wmh.workloads.camera import load_camera_dir

    meta = {**base.meta, "camera_rotation_only": True, "camera_mirror": bool(base.meta.get("mirrored"))}
    c2ws, Ks = load_camera_dir(meta, root=PROJECT_ROOT)
    c2ws = np.linalg.inv(c2ws[0]) @ c2ws.astype(np.float64)      # relative to the first frame
    max_chunks = (len(c2ws) - frames_first) // frames_per_chunk + 1
    n_chunks = n_chunks or max_chunks
    assert n_chunks <= max_chunks, f"{base.name}: path covers {max_chunks} chunks, asked for {n_chunks}"
    ends = [frames_first - 1 + c * frames_per_chunk for c in range(n_chunks)]
    poses = c2ws[ends]
    yp = np.array([(0.0, 0.0)] + [yaw_pitch(p[:3, :3]) for p in poses])
    yp[:, 0] = np.degrees(np.unwrap(np.radians(yp[:, 0])))
    actions = [{"move": [0, 0], "yaw": round(float(dy), 4), "pitch": round(float(dp), 4)}
               for dy, dp in np.diff(yp, axis=0)]
    return Workload(
        name=name or f"{base.name}_cam",
        source=base.source,
        init_image=base.init_image,
        prompt=base.prompt,
        chunk_actions=actions,
        poses=[p.reshape(-1).round(6).tolist() for p in poses],
        revisit_pairs=pose_revisit_pairs(poses, min_gap=min_gap),
        meta={**meta, "builder": "upstream_camera", "base": base.name, "chunk_end_frame": ends,
              # one K for the scorer; example 01 zooms (fx varies ~6%), the others are constant
              "intrinsics": Ks[:ends[-1] + 1].astype(np.float64).mean(axis=0).round(3).tolist(),
              "poses_note": "commanded c2w at each chunk's last frame, relative to frame 0, row-major 4x4"},
    )


def mirror_action(action: dict) -> dict:
    """Left-right mirror of an action: yaw and rightward motion change sign."""
    move = action.get("move", "none")
    if isinstance(move, str):
        move = {"left": "right", "right": "left"}.get(move, move)
    else:
        move = [move[0], -move[1]]
    return {**action, "move": move, "yaw": -action.get("yaw", 0.0)}


BUILDERS = {"repeat": repeat, "loop": loop, "out_and_back": out_and_back, "turn_swing": turn_swing,
            "upstream_camera": upstream_camera}
