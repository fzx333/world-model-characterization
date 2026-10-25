"""Canonical, model-independent workload format.

A workload is a fixed sequence of per-chunk actions. Actions are canonical
camera/movement commands; each adapter translates them into its model's
conditioning format, so every model sees the same interaction.

Canonical action (one per chunk), aligned with WBench's navigation intent layer
(third_party/WBench/src/models/navigation.py):
    {"move": [forward, right]   # WBench intent, e.g. W+D = [1, 1]; per-frame step size is
                                #   the model's `move_step`. Named moves ("forward", "back",
                                #   "left", "right", "none") are also accepted.
     "yaw": float,     # degrees over the chunk, + = turn right
     "pitch": float}   # degrees over the chunk, + = look up
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Workload:
    name: str
    source: str                         # WBench case id(s) this was derived from
    init_image: str                     # path to the conditioning image
    prompt: str
    chunk_actions: list[dict]           # one canonical action per chunk
    poses: list[list[float]] | None = None    # nominal camera pose per chunk, if known
    # (first_view_chunk, revisit_chunk) pairs at the same camera pose, for revisit LPIPS
    revisit_pairs: list[tuple[int, int]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def num_chunks(self) -> int:
        return len(self.chunk_actions)

    def revisit_chunks(self) -> set[int]:
        return {i for pair in self.revisit_pairs for i in pair}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path: Path) -> Workload:
        with open(path) as f:
            d = json.load(f)
        d["revisit_pairs"] = [tuple(p) for p in d.get("revisit_pairs", [])]
        return cls(**d)
