"""Score finished runs and write eval.json next to each trace. Run in the eval env.

    python scripts/evaluate.py runs/rq2_sweep
    python scripts/evaluate.py runs/rq2_sweep --force
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wmh.config import load_yaml, workload_path
from wmh.eval.revisit import revisit_lpips
from wmh.eval.wbench_metrics import score_run
from wmh.workloads.schema import Workload


def evaluate(run: Path) -> dict:
    cfg = load_yaml(run / "config.yaml")
    workload = Workload.load(workload_path(cfg["workload"]["name"]))
    result = {"wbench": score_run(run)}
    if workload.revisit_pairs:
        result["revisit_lpips"] = revisit_lpips(run, workload.revisit_pairs)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for done in sorted(args.root.rglob("DONE")):
        run = done.parent
        out = run / "eval.json"
        if out.exists() and not args.force:
            continue
        # Instrumented runs share outputs with their clean twin; only score clean ones.
        if run.name.startswith("instrumented-"):
            continue
        with open(out, "w") as f:
            json.dump(evaluate(run), f, indent=2)
        print(f"scored {run}")


if __name__ == "__main__":
    main()
