"""RQ1: KV bytes, peak memory, attention share, chunk latency and FPS vs interaction length.

    python analysis/rq1_scaling.py runs/rq1_scaling --out figures/rq1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from load import load_traces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq1"))
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    df = load_traces(args.root, warmup_chunks=args.warmup)
    # TODO: clean mode -> latency/FPS curves; instrumented mode -> attention share = t_attn_ms / t_chunk_ms;
    #       find the chunk index where attention share crosses 50%; max session length per 94 GB GPU.
    raise NotImplementedError


if __name__ == "__main__":
    main()
