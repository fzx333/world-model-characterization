"""Score finished runs and write eval.json next to each trace. Run in the eval env.

    python scripts/evaluate.py runs/rq2_sweep                     # all scorers
    python scripts/evaluate.py runs/rq2_sweep --scorers revisit   # just revisit LPIPS
    python scripts/evaluate.py runs/rq2_sweep --force             # recompute existing scores
    python scripts/evaluate.py runs/rq2_sweep --scorers camera --jobs 28   # CPU, runs in parallel

Scorers: `revisit` (LPIPS per revisit pair, its phase-matched same-gap control pairs, and frame change between
consecutive chunk-end frames; GPU helps), `camera` (generated camera rotation
from the video, rotation-only workloads; CPU), `wbench`.

Scores already in eval.json are kept, so a scorer can be added later without recomputing
the others; --force recomputes only the scorers selected with --scorers.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wmh.config import load_yaml, workload_path
from wmh.workloads.schema import Workload

SCORERS = ("revisit", "camera", "wbench")
# eval.json keys each scorer writes; a scorer reruns when any of its keys is missing.
RESULT_KEYS = {"revisit": ("revisit_lpips", "revisit_control", "frame_change"), "camera": ("camera",),
               "wbench": ("wbench",)}


def evaluate(run: Path, scorers: list[str], done: dict) -> dict:
    cfg = load_yaml(run / "config.yaml")
    workload = Workload.load(workload_path(cfg["workload"]["name"]))
    result = dict(done)
    if "wbench" in scorers and "wbench" not in result:
        from wmh.eval.wbench_metrics import score_run
        result["wbench"] = score_run(run)
    if "revisit" in scorers and not all(k in result for k in RESULT_KEYS["revisit"]) and workload.revisit_pairs:
        from wmh.eval.revisit import score_run
        result.update(score_run(run, workload.revisit_pairs, workload.poses))
    # Workloads replaying an upstream camera path carry that path's intrinsics.
    intrinsics = workload.meta.get("intrinsics") or cfg["model"].get("intrinsics")
    if "camera" in scorers and "camera" not in result and intrinsics:
        from wmh.eval.camera import rotation_only, score_run
        if rotation_only(workload.chunk_actions):
            result["camera"] = score_run(run, workload.chunk_actions, workload.revisit_pairs, intrinsics,
                                         cmd_poses=workload.poses)
    return result


def score_and_write(run: Path, scorers: list[str], force: bool) -> bool:
    out = run / "eval.json"
    done = {}
    if out.exists():
        with open(out) as f:
            done = json.load(f)
    stale = {k for s in scorers for k in RESULT_KEYS[s]} if force else set()
    keep = {k: v for k, v in done.items() if k not in stale}
    result = evaluate(run, scorers, keep)
    if result == done:
        return False
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--scorers", nargs="+", choices=SCORERS, default=list(SCORERS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="score this many runs in parallel")
    args = ap.parse_args()

    # Instrumented runs share outputs with their clean twin; only score clean ones.
    runs = [m.parent for m in sorted(args.root.rglob("DONE")) if not m.parent.name.startswith("instrumented-")]
    with ProcessPoolExecutor(args.jobs) as pool:
        for run, changed in zip(runs, pool.map(score_and_write, runs, [args.scorers] * len(runs),
                                               [args.force] * len(runs))):
            if changed:
                print(f"scored {run}", flush=True)


if __name__ == "__main__":
    main()
