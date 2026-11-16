from __future__ import annotations

import numpy as np

from wmh.core.adapter import ChunkMeta
from wmh.policies.base import CachePolicy, policy_rng
from wmh.policies.sink_window import sink_window_slots

SPREADS = ("even", "stratified", "gap")


class CoveragePolicy(CachePolicy):
    """RQ3 phase B stage 3: the sinks and recent window of `sink_window`, plus `k` older chunks spread
    over the history instead of chosen by view (`view_overlap`) or at random.

    The older candidates (oldest first; with `readmit`, every past chunk outside sink and window) are
    split into k contiguous strata of equal size, and one chunk is kept per stratum:
      - `spread: even`        the middle chunk of each stratum (deterministic, evenly spaced over history);
      - `spread: stratified`  a uniformly random chunk of each stratum (seeded by the session seed).
    `view_overlap rank: random` is the unstratified draw, so random -> stratified -> even isolates
    "guaranteed spread" from "randomness". It re-selects before every chunk; without `readmit` the
    candidates are only what is still cached, so the strata are over the surviving chunks, not all of
    history: irreversibly, `even` and `stratified` keep k of k + 1 positions and degenerate (`even` freezes
    the k - 1 oldest chunks and rotates one slot), so they are only run with `readmit`.
      - `spread: gap`         (RQ3 stage 6) thin the candidates greedily: drop, one at a time, the one whose
                              removal leaves the smallest gap (in chunks) between its neighbours (the kept
                              sinks / window / other candidates, bounded by -1 and the upcoming chunk);
                              ties drop the oldest. Deterministic and pose-free; irreversibly it keeps old
                              chunks alive with roughly even spacing over all of history (one eviction per
                              step), so it is the non-view rule that reaches back without re-admission.
    `per_scene: true` (stratified, gap) also seeds the draw by the workload name (`policy_rng`). For `gap`
    (RQ3 stage 8) it breaks ties between equal smallest gaps at random instead of dropping the oldest: the
    rule is unchanged (always a smallest-gap chunk goes) and covers history as well, but each scene thins
    along its own schedule, so the scene bootstrap covers schedule variance (the deterministic `gap` applies
    one schedule to every scene).
    With k = 0 it is `sink_window`.
    """

    name = "coverage"

    def __init__(self, sink: int = 1, window: int = 4, k: int = 4, spread: str = "even", per_scene: bool = False):
        if spread not in SPREADS:
            raise ValueError(f"spread must be one of {SPREADS}, got {spread!r}")
        if per_scene and spread not in ("stratified", "gap"):
            raise ValueError("per_scene only applies to spread: stratified or gap")
        super().__init__(sink=sink, window=window, k=k, spread=spread, **({"per_scene": True} if per_scene else {}))
        self.sink, self.window, self.k, self.spread, self.per_scene = sink, window, k, spread, per_scene
        self._rng = np.random.default_rng(0)

    def reset(self, workload, seed: int) -> None:
        self._rng = policy_rng(seed, workload, self.per_scene)

    def picks(self, n: int) -> list[int]:
        """Positions (0 = oldest) of the k picks among n > k candidates."""
        edges = np.arange(self.k + 1) * n // self.k        # k non-empty strata [edges[i], edges[i+1])
        lo, hi = edges[:-1], edges[1:]
        if self.spread == "even":
            return [int(p) for p in (lo + hi) // 2]
        return [int(self._rng.integers(a, b)) for a, b in zip(lo, hi)]

    def thin(self, older: list[int], fixed: set[int], step: int) -> list[int]:
        """`spread: gap`: the k of `older` (idx, oldest first) left after greedy smallest-gap thinning
        (ties: the oldest, or with `per_scene` a random one)."""
        keep, fixed = list(older), sorted(fixed)
        while len(keep) > self.k:
            pts = sorted([-1, step, *fixed, *keep])
            pos = {c: i for i, c in enumerate(pts)}
            gaps = [pts[pos[c] + 1] - pts[pos[c] - 1] for c in keep]
            if self.per_scene:
                ties = np.flatnonzero(np.asarray(gaps) == min(gaps))
                keep.pop(int(ties[0] if len(ties) == 1 else self._rng.choice(ties)))
            else:
                keep.pop(int(np.argmin(gaps)))  # first minimum = oldest on ties
        return keep

    def select(self, cached: list[ChunkMeta], step: int) -> list[int]:
        base, older = sink_window_slots(cached, self.sink, self.window)
        if self.k > 0 and older:
            if len(older) <= self.k:
                base |= set(older)
            elif self.spread == "gap":
                base |= set(self.thin(older, base, step))
            else:
                base |= {older[p] for p in self.picks(len(older))}
        return [c.idx for c in cached if c.idx in base]
