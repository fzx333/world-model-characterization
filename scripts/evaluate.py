"""Score finished runs and write eval.json next to each trace. Run in the eval env.

    python scripts/evaluate.py runs/rq2_sweep                     # all scorers
    python scripts/evaluate.py runs/rq2_sweep --scorers revisit   # just revisit LPIPS
    python scripts/evaluate.py runs/rq2_sweep --force             # recompute existing scores

Scores already in eval.json are kept unless --force, so a scorer can be added later
without recomputing the others.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wmh.config import load_yaml, workload_path
from wmh.workloads.schema import Workload

SCORERS = ("revisit", "wbench")


def evaluate(run: Path, scorers: list[str], done: dict) -> dict:
    cfg = load_yaml(run / "config.yaml")
    workload = Workload.load(workload_path(cfg["workload"]["name"]))
    result = dict(done)
    if "wbench" in scorers and "wbench" not in result:
        from wmh.eval.wbench_metrics import score_run
        result["wbench"] = score_run(run)
    if "revisit" in scorers and "revisit_lpips" not in result and workload.revisit_pairs:
        from wmh.eval.revisit import revisit_lpips
        result["revisit_lpips"] = revisit_lpips(run, workload.revisit_pairs)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--scorers", nargs="+", choices=SCORERS, default=list(SCORERS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for marker in sorted(args.root.rglob("DONE")):
        run = marker.parent
        # Instrumented runs share outputs with their clean twin; only score clean ones.
        if run.name.startswith("instrumented-"):
            continue
        out = run / "eval.json"
        done = {}
        if out.exists() and not args.force:
            with open(out) as f:
                done = json.load(f)
        result = evaluate(run, args.scorers, done)
        if result == done:
            continue
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"scored {run}")


if __name__ == "__main__":
    main()
