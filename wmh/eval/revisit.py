"""Revisit consistency: LPIPS between the first view and the revisit at the same camera pose."""

from __future__ import annotations

from pathlib import Path


def revisit_lpips(run_dir: Path, revisit_pairs: list[tuple[int, int]]) -> dict[str, float]:
    """Returns {"<first>-><revisit>": lpips, ...} from run_dir/keyframes."""
    # TODO
    raise NotImplementedError
