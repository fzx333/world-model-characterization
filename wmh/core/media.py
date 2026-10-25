"""Streaming video / keyframe output for a run.

imageio is imported lazily: it lives in the model envs, not in `wmh`'s own dependencies.
"""

from __future__ import annotations

from pathlib import Path


class VideoWriter:
    """Appends chunks to video.mp4 as they are generated (never holds the whole session)."""

    def __init__(self, path: Path, fps: int):
        self.path = Path(path)
        self.fps = fps
        self._writer = None

    def __enter__(self) -> VideoWriter:
        import imageio

        # Same encoder settings as upstream save_video (wan/utils/utils.py).
        self._writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264", quality=8)
        return self

    def __exit__(self, *exc) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def append(self, frames) -> None:
        """frames: (T, H, W, C) uint8."""
        for frame in frames:
            self._writer.append_data(frame)


def save_keyframes(out_dir: Path, chunk_idx: int, frames) -> None:
    """Save the last frame of a chunk named in the workload's revisit pairs, for LPIPS later.

    Only the last frame: revisit pairs match chunks by their end pose (wmh/workloads/builders.py),
    and a chunk's last frame is the one at that pose. Lossless PNG: `keyframes/chunk<idx>.png`.
    """
    import imageio

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(keyframe_path(out_dir, chunk_idx), frames[-1])


def keyframe_path(out_dir: Path, chunk_idx: int) -> Path:
    return Path(out_dir) / f"chunk{chunk_idx:04d}.png"
