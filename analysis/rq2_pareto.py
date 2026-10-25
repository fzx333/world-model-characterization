"""RQ2: cache budget vs revisit consistency — systems/quality Pareto frontier.

    python analysis/rq2_pareto.py runs/rq2_sweep --out figures/rq2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from load import load_evals, load_traces


def make(runs: Path, out: Path) -> list[Path]:
    """Figures for every finished run under `runs`. Returns the files written."""
    traces = load_traces(runs)  # noqa: F841
    evals = load_evals(runs)  # noqa: F841
    # TODO: per run, aggregate peak memory / mean FPS from traces, join with evals,
    #       plot memory (or FPS) vs revisit LPIPS per model, mark the Pareto front.
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq2"))
    args = ap.parse_args()
    for f in make(args.root, args.out):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
