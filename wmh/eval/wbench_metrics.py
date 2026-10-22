"""Thin wrapper over WBench's scorers. Runs in the eval env, on a finished run directory."""

from __future__ import annotations

from pathlib import Path

METRICS = ("spatial_consistency", "geometric_consistency", "subject_consistency", "navigation")


def score_run(run_dir: Path, metrics: tuple[str, ...] = METRICS) -> dict[str, float]:
    # TODO: load video.mp4 (+ workload) and call into third_party/WBench
    raise NotImplementedError
