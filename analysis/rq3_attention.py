"""RQ3: attention mass over past chunks by age and by camera-view overlap; retention policy comparison.

    python analysis/rq3_attention.py runs/rq3_attention --out figures/rq3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from load import load_evals, load_traces


def make(runs: Path, out: Path) -> list[Path]:
    """Figures for every finished run under `runs`. Returns the files written."""
    traces = load_traces(runs)  # noqa: F841
    evals = load_evals(runs)  # noqa: F841
    # TODO: explode extra.attn_mass into (chunk_idx, past_idx, mass); bin by age = chunk_idx - past_idx
    #       and by view overlap; compare policies at equal budget.
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3"))
    args = ap.parse_args()
    for f in make(args.root, args.out):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
