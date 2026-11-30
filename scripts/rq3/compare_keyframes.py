"""Are two runs' keyframes byte-identical, and if not, how far apart? (RQ3 stage 22's gate; stages 20-21 did the same check.)

    python scripts/rq3/compare_keyframes.py <run dir A> <run dir B> [--first 0] [--last 37]

Per chunk in the range, every keyframe file must exist in both runs. Exit code 1 if any differs or is missing, so it can
stand between two commands of a job. For files that differ: the first chunk, the share of differing pixels, the largest
and mean absolute difference (0-255) per chunk. Needs numpy and Pillow only (any model env).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def compare(a: Path, b: Path, first: int, last: int) -> bool:
    same, missing, diff = 0, [], []
    for c in range(first, last + 1):
        fa, fb = (d / "keyframes" / f"chunk{c:04d}.png" for d in (a, b))
        if not (fa.exists() and fb.exists()):
            missing.append(c)
        elif fa.read_bytes() == fb.read_bytes():
            same += 1
        else:
            x, y = (np.asarray(Image.open(f).convert("RGB")).astype(int) for f in (fa, fb))
            d = np.abs(x - y) if x.shape == y.shape else None
            diff.append((c, "shapes differ" if d is None else
                         f"{(d > 0).any(-1).mean():.2%} of pixels, max {d.max()}, mean {d.mean():.3f}"))
    print(f"{a}\n{b}\nchunks {first}-{last}: {same} of {last - first + 1} keyframe files byte-identical,"
          f" {len(diff)} differ, {len(missing)} missing{f' ({missing})' if missing else ''}")
    for c, how in diff:
        print(f"  chunk {c}: {how}")
    return not diff and not missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=37)
    args = ap.parse_args()
    sys.exit(0 if compare(args.a, args.b, args.first, args.last) else 1)


if __name__ == "__main__":
    main()
