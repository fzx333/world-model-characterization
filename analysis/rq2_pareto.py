"""RQ2: cache budget vs revisit consistency — systems/quality Pareto frontier.

    python analysis/rq2_pareto.py runs/rq2_sweep --out figures/rq2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from load import load_evals, load_traces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq2"))
    args = ap.parse_args()

    traces = load_traces(args.root)
    evals = load_evals(args.root)
    # TODO: per run, aggregate peak memory / mean FPS from traces, join with evals,
    #       plot memory (or FPS) vs revisit LPIPS per model, mark the Pareto front.
    raise NotImplementedError


if __name__ == "__main__":
    main()
