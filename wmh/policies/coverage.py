from __future__ import annotations

import numpy as np

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy
from wmh.policies.sink_window import sink_window_slots

SPREADS = ("even", "stratified")


class CoveragePolicy(CachePolicy):
    """RQ3 phase B stage 3: the sinks and recent window of `sink_window`, plus `k` older chunks spread
    over the history instead of chosen by view (`view_overlap`) or at random.

    The older candidates (oldest first; with `readmit`, every past chunk outside sink and window) are
    split into k contiguous strata of equal size, and one chunk is kept per stratum:
      - `spread: even`        the middle chunk of each stratum (deterministic, evenly spaced over history);
      - `spread: stratified`  a uniformly random chunk of each stratum (seeded by the session seed).
    `view_overlap rank: random` is the unstratified draw, so random -> stratified -> even isolates
    "guaranteed spread" from "randomness". It re-selects before every chunk; without `readmit` the
    candidates are only what is still cached, so the spread is over the surviving chunks, not all of
    history. With k = 0 it is `sink_window`.
    """

    name = "coverage"

    def __init__(self, sink: int = 1, window: int = 4, k: int = 4, spread: str = "even"):
        if spread not in SPREADS:
            raise ValueError(f"spread must be one of {SPREADS}, got {spread!r}")
        super().__init__(sink=sink, window=window, k=k, spread=spread)
        self.sink, self.window, self.k, self.spread = sink, window, k, spread
        self._rng = np.random.default_rng(0)

    def reset(self, workload, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def picks(self, n: int) -> list[int]:
        """Positions (0 = oldest) of the k picks among n > k candidates."""
        edges = np.arange(self.k + 1) * n // self.k        # k non-empty strata [edges[i], edges[i+1])
        lo, hi = edges[:-1], edges[1:]
        if self.spread == "even":
            return [int(p) for p in (lo + hi) // 2]
        return [int(self._rng.integers(a, b)) for a, b in zip(lo, hi)]

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        base, older = sink_window_slots(cached, self.sink, self.window)
        if self.k > 0 and older:
            base |= set(older) if len(older) <= self.k else {older[p] for p in self.picks(len(older))}
        return [c.idx for c in cached if c.idx in base]
