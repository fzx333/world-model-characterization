"""Turn base WBench cases into the session shapes each RQ needs."""

from __future__ import annotations

import itertools

from wmh.workloads.schema import Workload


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


def loop(base: Workload, name: str | None = None) -> Workload:
    """RQ2: a navigation case whose trajectory closes a loop; derive revisit_pairs from poses."""
    # TODO: integrate actions into poses, find chunk pairs with matching pose
    raise NotImplementedError


def out_and_back(base: Workload, revisit_at: list[int], name: str | None = None) -> Workload:
    """Revisit test: go out for k chunks and retrace the inverse path, for each k in `revisit_at` (e.g. 20, 100)."""
    # TODO: invert canonical actions (forward<->back, negate yaw/pitch), record (first_view, revisit) pairs
    raise NotImplementedError


BUILDERS = {"repeat": repeat, "loop": loop, "out_and_back": out_and_back}
