from __future__ import annotations

import numpy as np

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy, policy_rng
from wmh.policies.sink_window import sink_window_slots
from wmh.workloads.overlap import FOV_DEG, N_POINTS, fov_overlap, sphere_points

RANKS = ("overlap", "random")


class ViewOverlapPolicy(CachePolicy):
    """RQ3 phase B: the sinks and recent window of `sink_window`, plus the `k` older cached chunks
    whose view overlaps the upcoming chunk's view most.

    Views are the workload's commanded chunk-end poses (`Workload.poses`): chunk `step`'s pose for
    the upcoming view, chunk j's for each cached chunk. Overlap is HY-World's FOV measure
    (`workloads/overlap.py`), normalized by the upcoming view; ties go to the more recent chunk.
    It re-selects before every chunk from what is still cached, so an evicted chunk never returns.

    `rank: random` is the control: the same slots, filled with k older chunks drawn at random
    (seeded by the session seed), so "the right old chunks" can be told apart from "any old chunks".
    `policy_seed` seeds that draw independently of the session (generation) seed, so the same session
    can be re-run with a different draw (draw-to-draw variability, RQ3 stage 4); unset, it is the session
    seed, and `policy_seed` = session seed reproduces the unset draw. `per_scene: true` also seeds it by the
    workload name (`policy_rng`), so scenes don't share one schedule (RQ3 stage 5). With k = 0 it is `sink_window`.
    """

    name = "view_overlap"

    def __init__(self, sink: int = 1, window: int = 4, k: int = 4, rank: str = "overlap",
                 fov: tuple[float, float] | list[float] = FOV_DEG, points: int = N_POINTS,
                 policy_seed: int | None = None, per_scene: bool = False):
        if rank not in RANKS:
            raise ValueError(f"rank must be one of {RANKS}, got {rank!r}")
        if (policy_seed is not None or per_scene) and rank != "random":
            raise ValueError("policy_seed / per_scene only apply to rank: random")
        super().__init__(sink=sink, window=window, k=k, rank=rank,
                         **({} if policy_seed is None else {"policy_seed": policy_seed}),
                         **({"per_scene": True} if per_scene else {}))
        self.sink, self.window, self.k, self.rank = sink, window, k, rank
        self.policy_seed, self.per_scene = policy_seed, per_scene
        self.fov = tuple(fov)
        self._pts = sphere_points(points) if rank == "overlap" else None
        self._poses = None
        self._rng = np.random.default_rng(0)

    def reset(self, workload, seed: int) -> None:
        self._rng = policy_rng(seed if self.policy_seed is None else self.policy_seed, workload, self.per_scene)
        self._poses = None if workload.poses is None else np.asarray(workload.poses, dtype=float).reshape(-1, 4, 4)

    def scores(self, idx: list[int], step: int) -> np.ndarray:
        """Overlap of each chunk in `idx` with the view of chunk `step`."""
        if self._poses is None:
            raise ValueError("view_overlap needs a workload with per-chunk poses (policy.reset not called, "
                             "or the workload has no poses)")
        return fov_overlap(self._poses[step], self._poses[idx], self._pts, self.fov)

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        base, older = sink_window_slots(cached, self.sink, self.window)
        if self.k > 0 and older:
            if len(older) <= self.k:
                base |= set(older)
            elif self.rank == "random":
                base |= set(int(i) for i in self._rng.choice(older, size=self.k, replace=False))
            else:
                s = self.scores(older, step)
                order = sorted(range(len(older)), key=lambda i: (-s[i], -older[i]))
                base |= {older[i] for i in order[:self.k]}
        return [c.idx for c in cached if c.idx in base]
