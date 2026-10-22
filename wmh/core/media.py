"""Streaming video / keyframe output for a run."""

from __future__ import annotations

from pathlib import Path


class VideoWriter:
    """Appends chunks to video.mp4 as they are generated (never holds the whole session)."""

    def __init__(self, path: Path, fps: int):
        self.path = Path(path)
        self.fps = fps

    def __enter__(self) -> VideoWriter:
        # TODO: open writer (e.g. imageio/ffmpeg)
        raise NotImplementedError

    def __exit__(self, *exc) -> None:
        # TODO
        pass

    def append(self, frames) -> None:
        # TODO
        raise NotImplementedError


def save_keyframes(out_dir: Path, chunk_idx: int, frames) -> None:
    """Save frames of chunks named in the workload's revisit pairs, for LPIPS later."""
    # TODO
    raise NotImplementedError
