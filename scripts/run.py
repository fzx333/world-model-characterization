"""Run an experiment grid (or part of it).

    python scripts/run.py configs/experiments/rq1_scaling.yaml --dry-run
    python scripts/run.py configs/experiments/rq1_scaling.yaml --filter model=lingbot
    python scripts/run.py configs/experiments/rq2_sweep.yaml --filter model=lingbot --index $SLURM_ARRAY_TASK_ID

Each model needs its own conda env, so a single invocation should cover one
model (use --filter model=...). The model is loaded once and reused for all its runs.
"""

from __future__ import annotations

import argparse
import itertools
import logging

from wmh.config import expand_experiment, filter_specs
from wmh.core.rundir import ended_in_oom, is_complete, run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE",
                    help="keys: model, workload, policy, mode, seed (repeatable; a repeated key = any of its values)")
    ap.add_argument("--index", type=int, help="run only the i-th spec (SLURM array task)")
    ap.add_argument("--shard", metavar="I/N",
                    help="run every N-th spec starting at I, in one process (one model load and, for "
                         "Matrix-Game, one VAE autotune for the lot; for many short runs)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun even if DONE")
    ap.add_argument("--fail-on-oom", action="store_true",
                    help="stop with exit code 1 after a run that ended in OOM: for sweeps where no run should (an OOM is otherwise "
                         "a result). Later sessions of a LingBot process that came near OOM aren't reproducible (RQ3 stage 23)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    specs = filter_specs(expand_experiment(args.experiment), args.filter)
    if args.index is not None:
        specs = [specs[args.index]]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        assert 0 <= i < n, f"--shard {args.shard}: need 0 <= I < N"
        specs = specs[i::n]

    if args.dry_run:
        for i, s in enumerate(specs):
            status = "done" if is_complete(run_dir(s)) else "todo"
            print(f"[{i:3d}] {status}  {s.run_id}")
        print(f"{len(specs)} runs")
        return

    # Imported here so --dry-run works without any model env.
    from wmh.adapters import make_adapter
    from wmh.core.runner import run_one

    for _, group in itertools.groupby(sorted(specs, key=lambda s: s.model_name), key=lambda s: s.model_name):
        group = list(group)
        adapter = make_adapter(group[0].model)
        adapter.load()
        try:
            for spec in group:
                out = run_one(spec, adapter, force=args.force)
                if args.fail_on_oom and ended_in_oom(out):
                    raise SystemExit(f"--fail-on-oom: {spec.run_id} ran out of memory")
        finally:
            adapter.close()


if __name__ == "__main__":
    main()
