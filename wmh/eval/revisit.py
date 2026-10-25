"""Revisit consistency: LPIPS between the first view and the revisit at the same camera pose.

Runs in the eval env (torch + lpips, imported lazily). Each pair compares the two chunks'
saved last frames (`keyframes/chunk<idx>.png`, see wmh/core/media.py), which sit at the
same nominal pose. Pairs whose revisit chunk was never generated (an OOM run) are skipped.
"""

from __future__ import annotations

from pathlib import Path

from wmh.core.media import keyframe_path


def pair_key(first: int, revisit: int) -> str:
    return f"{first}->{revisit}"


def revisit_lpips(run_dir: Path, revisit_pairs: list[tuple[int, int]], net: str = "alex",
                  batch_size: int = 32) -> dict[str, float]:
    """Returns {"<first>-><revisit>": lpips, ...} from run_dir/keyframes."""
    import imageio.v3 as iio
    import lpips
    import numpy as np
    import torch

    kf = Path(run_dir) / "keyframes"
    pairs = [(a, b) for a, b in revisit_pairs
             if keyframe_path(kf, a).exists() and keyframe_path(kf, b).exists()]
    if not pairs:
        return {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    cache: dict[int, torch.Tensor] = {}

    def image(idx: int) -> torch.Tensor:
        if idx not in cache:
            x = np.asarray(iio.imread(keyframe_path(kf, idx)))[..., :3]
            cache[idx] = torch.from_numpy(x).permute(2, 0, 1).float() / 127.5 - 1   # [-1, 1]
        return cache[idx]

    out = {}
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            x0 = torch.stack([image(a) for a, _ in batch]).to(device)
            x1 = torch.stack([image(b) for _, b in batch]).to(device)
            d = model(x0, x1).flatten().cpu().tolist()
            out.update({pair_key(a, b): v for (a, b), v in zip(batch, d)})
    return out
