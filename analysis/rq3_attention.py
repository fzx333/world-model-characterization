"""RQ3: attention mass over past chunks by age and by camera-view overlap; retention policy comparison.

    python analysis/rq3_attention.py runs/rq3_attention --out figures/rq3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from load import load_evals, load_traces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3"))
    args = ap.parse_args()

    traces = load_traces(args.root)
    evals = load_evals(args.root)
    # TODO: explode extra.attn_mass into (chunk_idx, past_idx, mass); bin by age = chunk_idx - past_idx
    #       and by view overlap; compare policies at equal budget.
    raise NotImplementedError


if __name__ == "__main__":
    main()
