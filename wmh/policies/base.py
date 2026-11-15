from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from wmh.core.adapter import ChunkMeta

if TYPE_CHECKING:
    from wmh.workloads.schema import Workload


class CachePolicy(ABC):
    """Decides which cached chunks the next chunk may attend to (the rest are evicted)."""

    name: str = "base"
    external: bool = True   # False = let the model manage its own cache (adapter.apply_policy not called)
    # True (config `readmit: true`, any external policy): evicted chunks go to host memory instead of being
    # freed, `select` sees cached + offloaded chunks, and `keep` may bring offloaded ones back (RQ3 stage 2).
    readmit: bool = False

    def __init__(self, **params):
        self.params = params

    def reset(self, workload: Workload, seed: int) -> None:
        """Start of a session (called by the runner after `adapter.reset`). Policies that need the
        workload (e.g. the upcoming chunk's commanded pose) or a seeded RNG set them up here."""

    @abstractmethod
    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        """Return the idx values of chunks to keep, given the cache before generating chunk `step`
        (with `readmit`: the cached and the offloaded chunks, oldest first)."""


def policy_rng(seed: int, workload: Workload, per_scene: bool = False) -> np.random.Generator:
    """RNG of a randomized policy for one session. By default seeded by `seed` alone, so with re-admission
    (the same candidates in every scene) every scene with that seed draws the same chunk schedule. With
    `per_scene`, also by a stable hash of the workload name: each scene draws its own schedule, so a
    bootstrap over scenes covers draw-to-draw variance (RQ3 stage 5)."""
    if not per_scene:
        return np.random.default_rng(seed)
    return np.random.default_rng([seed, zlib.crc32(workload.name.encode())])
