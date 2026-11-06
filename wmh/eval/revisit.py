"""Revisit consistency: LPIPS between the first view and the revisit at the same camera pose.

Runs in the eval env (torch + lpips, imported lazily). Each pair compares the two chunks'
saved last frames (`keyframes/chunk<idx>.png`, see wmh/core/media.py), which sit at the
same nominal pose. Pairs whose revisit chunk was never generated (an OOM run) are skipped.

Two references come with the revisit scores, both from the same keyframes:

- Phase-matched same-gap control (`control_pairs`): for each revisit pair (a, b), the
  `n_control` pairs (c, c + b - a) nearest in time (smallest |c - a|, at most `max_shift`
  chunks away) from the same run that are neither revisit pairs nor near the same place
  (end poses closer than `min_pos` units and `min_rot_deg` degrees; a near-revisit would
  bias the control low). Each control spans almost the same part of the session as its
  revisit, so it changes about as fast: a video that changes slowly there scores low on
  both. A revisit only shows memory of the place if it scores below its control. Pairs
  with no candidate get no control: in the closed loops every pair at a lap-multiple gap
  is a revisit. (Until 2026-11-05 controls were drawn at random from the whole run, which
  mismatched session phase where the change rate drifts; docs/results/rq2.md.)
- Frame change (`frame_change`): LPIPS and mean |pixel difference| (0-255) between each
  chunk's last frame and the previous chunk's, i.e. how fast the video changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wmh.core.media import keyframe_path

N_CONTROL = 4
MAX_SHIFT = 8          # chunks between a control's first chunk and the revisit's
MIN_POS = 1.0          # a control's two end poses differ by >= 1 chunk of forward travel
MIN_ROT_DEG = 10.0     # ... or by >= 10 degrees


def pair_key(first: int, revisit: int) -> str:
    return f"{first}->{revisit}"


def _near_place(poses: np.ndarray, c: int, d: int, min_pos: float, min_rot_deg: float) -> bool:
    pc, pd_ = poses[c], poses[d]
    d_pos = np.linalg.norm(pc[:3, 3] - pd_[:3, 3])
    cos = (np.trace(pc[:3, :3].T @ pd_[:3, :3]) - 1) / 2
    return d_pos < min_pos and np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) < min_rot_deg


def control_pairs(revisit_pairs: list[tuple[int, int]], available: set[int], poses=None,
                  n_control: int = N_CONTROL, max_shift: int = MAX_SHIFT, min_pos: float = MIN_POS,
                  min_rot_deg: float = MIN_ROT_DEG) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """For each revisit pair with both chunks in `available`, up to `n_control` same-gap
    pairs (c, c + gap) with both chunks available that are not revisit pairs and, given
    `poses` ((C, 4, 4) or (C, 16) nominal end poses), not near the same place; nearest
    in time first (|c - a|, earlier on ties), within `max_shift` chunks."""
    revisits = {(int(a), int(b)) for a, b in revisit_pairs}
    if poses is not None:
        poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    out = {}
    for a, b in sorted(revisits):
        if a not in available or b not in available:
            continue
        gap = b - a
        cand = [(c, c + gap) for c in range(a - max_shift, a + max_shift + 1)
                if c != a and c in available and c + gap in available and (c, c + gap) not in revisits
                and (poses is None or not _near_place(poses, c, c + gap, min_pos, min_rot_deg))]
        out[(a, b)] = sorted(cand, key=lambda p: (abs(p[0] - a), p[0]))[:n_control]
    return out


class _Scorer:
    """Batched LPIPS on keyframes, each image decoded once."""

    def __init__(self, kf: Path, net: str, batch_size: int):
        import lpips
        import torch

        self.torch, self.kf, self.batch_size = torch, kf, batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        self.images: dict[int, np.ndarray] = {}

    def array(self, idx: int) -> np.ndarray:
        import imageio.v3 as iio

        if idx not in self.images:
            self.images[idx] = np.asarray(iio.imread(keyframe_path(self.kf, idx)))[..., :3]
        return self.images[idx]

    def tensor(self, idx: int):
        return self.torch.from_numpy(self.array(idx)).permute(2, 0, 1).float() / 127.5 - 1   # [-1, 1]

    def lpips(self, pairs: list[tuple[int, int]]) -> dict[tuple[int, int], float]:
        out = {}
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i:i + self.batch_size]
                x0 = self.torch.stack([self.tensor(a) for a, _ in batch]).to(self.device)
                x1 = self.torch.stack([self.tensor(b) for _, b in batch]).to(self.device)
                out.update(zip(batch, self.model(x0, x1).flatten().cpu().tolist()))
        return out


def score_run(run_dir: Path, revisit_pairs: list[tuple[int, int]], poses=None, net: str = "alex",
              batch_size: int = 32, **control_opts) -> dict:
    """eval.json entries for one run:
        revisit_lpips    {"<a>-><b>": lpips}
        revisit_control  {"<a>-><b>": {"<c>-><d>": lpips, ...}}   ({} where no control exists)
        frame_change     {"lpips": {"<c>": v}, "mae": {"<c>": v}}  (chunk c vs c - 1)
    """
    kf = Path(run_dir) / "keyframes"
    available = {int(p.stem.removeprefix("chunk")) for p in kf.glob("chunk*.png")}
    controls = control_pairs(revisit_pairs, available, poses, **control_opts)
    if not controls:
        return {}
    steps = [(c - 1, c) for c in sorted(available) if c - 1 in available]
    todo = set(controls) | {p for ps in controls.values() for p in ps} | set(steps)

    scorer = _Scorer(kf, net, batch_size)
    lp = scorer.lpips(sorted(todo))
    mae = {c: float(np.abs(scorer.array(c).astype(np.int16) - scorer.array(p)).mean()) for p, c in steps}
    return {
        "revisit_lpips": {pair_key(a, b): lp[a, b] for a, b in controls},
        "revisit_control": {pair_key(a, b): {pair_key(*p): lp[p] for p in ps} for (a, b), ps in controls.items()},
        "frame_change": {"lpips": {str(c): lp[p, c] for p, c in steps}, "mae": {str(c): v for c, v in mae.items()}},
    }

