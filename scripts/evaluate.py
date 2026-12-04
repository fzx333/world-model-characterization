"""Score finished runs and write eval.json next to each trace. Run in the eval env.

    python scripts/evaluate.py runs/rq2_sweep                     # all scorers
    python scripts/evaluate.py runs/rq2_sweep --scorers revisit   # just revisit LPIPS
    python scripts/evaluate.py runs/rq2_sweep --force             # recompute existing scores
    python scripts/evaluate.py runs/rq2_sweep --scorers camera --jobs 28   # CPU, runs in parallel
    python scripts/evaluate.py runs/rq3_retention --scorers fidelity --ref-root runs/rq2_sweep
    python scripts/evaluate.py runs/rq3_lingbot33_held --scorers wbench          # in wm-wbench, on a GPU
    python scripts/evaluate.py runs/rq2_sweep --scorers wbench --select 'lingbot/rq2_loop_*/sink_window-sink1-window4/*' --shard 0/4

Scorers: `revisit` (LPIPS per revisit pair, its phase-matched same-gap control pairs, and frame change between
consecutive chunk-end frames; GPU helps), `camera` (generated camera rotation
from the video, rotation-only workloads; CPU), `wbench` (WBench tier-1 metrics per chunk, `wm-wbench` env, GPU;
`--wbench-chunks`, `--wbench-stride`; `wmh/eval/wbench_metrics.py`), `fidelity` (LPIPS / PSNR per chunk to the same session under a reference
policy: `--ref-root`, `--ref-policy model=tag`, `--ref-seed` or `--ref-seed-offset`; RQ3 phase B, `wmh/eval/fidelity.py`).

`--select GLOB` (repeatable, relative to root) limits the runs; `--shard I/N` scores the I-th of N groups of sessions
(model, workload, seed): all runs of one session land in the same shard, so paired rows never mix processes or GPUs.

Scores already in eval.json are kept, so a scorer can be added later without recomputing
the others; --force recomputes only the scorers selected with --scorers.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from wmh.config import load_yaml, workload_path
from wmh.workloads.schema import Workload

SCORERS = ("revisit", "camera", "wbench", "fidelity")
# eval.json keys each scorer writes; a scorer reruns when any of its keys is missing.
RESULT_KEYS = {"revisit": ("revisit_lpips", "revisit_control", "frame_change"), "camera": ("camera",),
               "wbench": ("wbench",), "fidelity": ("fidelity",)}


def evaluate(run: Path, scorers: list[str], done: dict, ref: dict | None = None, wbench: dict | None = None) -> dict:
    """`ref` (fidelity): {"root": Path, "policy": {model: policy tag}, "seed": int | None, "seed_offset": int | None}; the
    reference seed is `seed` if given, else the run's own seed plus `seed_offset` (default 0). `wbench`: keyword
    arguments for `wbench_metrics.score_run` (`chunks`, `stride`)."""
    cfg = load_yaml(run / "config.yaml")
    workload = Workload.load(workload_path(cfg["workload"]["name"]))
    result = dict(done)
    if "wbench" in scorers and "wbench" not in result:
        from wmh.eval.wbench_metrics import score_run
        result["wbench"] = score_run(run, **(wbench or {}))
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
    if "fidelity" in scorers and ref:
        from wmh.eval.fidelity import ref_key, reference_run, score_run
        ref_seed = ref.get("seed")
        if ref_seed is None and ref.get("seed_offset"):
            ref_seed = cfg["seed"] + ref["seed_offset"]
        ref_run = reference_run(run, cfg["model"]["name"], cfg["workload"]["name"], cfg["seed"], ref["root"],
                                ref["policy"], ref_seed)
        if ref_run is not None and ref_key(ref_run) not in result.get("fidelity", {}):
            result["fidelity"] = {**result.get("fidelity", {}), ref_key(ref_run): score_run(run, ref_run)}
    return result


def score_and_write(run: Path, scorers: list[str], force: bool, ref: dict | None = None,
                    wbench: dict | None = None) -> bool:
    out = run / "eval.json"
    done = {}
    if out.exists():
        with open(out) as f:
            done = json.load(f)
    stale = {k for s in scorers for k in RESULT_KEYS[s]} if force else set()
    keep = {k: v for k, v in done.items() if k not in stale}
    result = evaluate(run, scorers, keep, ref, wbench)
    if result == done:
        return False
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    return True


def parse_chunks(spec: str | None) -> set[int] | None:
    """"38-60" -> {38, ..., 60}; "5" -> {5}; None -> None (all chunks)."""
    if spec is None:
        return None
    a, _, b = spec.partition("-")
    return set(range(int(a), int(b or a) + 1))


def session_key(run: Path) -> tuple[str, str, str]:
    """(model, workload, seed) of runs/<exp>/<model>/<workload>/<policy>/<mode>-seed<k>."""
    return run.parent.parent.parent.name, run.parent.parent.name, run.name.rsplit("seed", 1)[-1]


def select_runs(root: Path, globs: list[str], shard: str | None, include_instrumented: bool) -> list[Path]:
    """Finished runs under `root` (matching any of `globs`), only the `shard` "I/N"-th group of sessions."""
    if globs:
        runs = sorted({m.parent for g in globs for m in root.glob(g.rstrip("/") + "/DONE")})
    else:
        runs = [m.parent for m in sorted(root.rglob("DONE"))]
    runs = [r for r in runs if include_instrumented or not r.name.startswith("instrumented-")]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        sessions = sorted({session_key(r) for r in runs})
        mine = {k for j, k in enumerate(sessions) if j % n == i}
        runs = [r for r in runs if session_key(r) in mine]
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--scorers", nargs="+", choices=SCORERS, default=list(SCORERS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="score this many runs in parallel")
    ap.add_argument("--ref-root", type=Path, default=Path("runs/rq2_sweep"),
                    help="fidelity: experiment root holding the reference runs")
    ap.add_argument("--ref-policy", action="append", default=[], metavar="MODEL=TAG",
                    help="fidelity: reference policy tag per model (default: wmh.eval.fidelity.REF_POLICY)")
    ap.add_argument("--ref-seed", type=int, default=None, help="fidelity: reference seed (default: the run's own)")
    ap.add_argument("--ref-seed-offset", type=int, default=None,
                    help="fidelity: reference seed = the run's own + this (per-scene seeds, e.g. another session of the same scene)")
    ap.add_argument("--include-instrumented", action="store_true",
                    help="also score instrumented runs (e.g. fidelity of a capture replay to its clean twin)")
    ap.add_argument("--select", action="append", default=[], metavar="GLOB",
                    help="only runs matching this glob, relative to root (repeatable)")
    ap.add_argument("--shard", default=None, metavar="I/N", help="only the I-th of N groups of sessions")
    ap.add_argument("--wbench-chunks", default=None, metavar="A-B",
                    help="wbench: score only chunks A..B (inclusive); default all")
    ap.add_argument("--wbench-stride", type=int, default=1,
                    help="wbench: score every n-th anchor frame of the heavy metrics (MUSIQ, CLIP-L, AMT, RAFT)")
    args = ap.parse_args()
    from wmh.eval.fidelity import REF_POLICY
    if args.ref_seed is not None and args.ref_seed_offset is not None:
        ap.error("--ref-seed and --ref-seed-offset are exclusive")
    ref = {"root": args.ref_root, "seed": args.ref_seed, "seed_offset": args.ref_seed_offset,
           "policy": {**REF_POLICY, **dict(p.split("=", 1) for p in args.ref_policy)}}

    wbench = {"stride": args.wbench_stride, "chunks": parse_chunks(args.wbench_chunks)}

    # Instrumented runs share outputs with their clean twin; only score clean ones.
    runs = select_runs(args.root, args.select, args.shard, args.include_instrumented)
    with ProcessPoolExecutor(args.jobs) as pool:
        score = partial(score_and_write, scorers=args.scorers, force=args.force, ref=ref, wbench=wbench)
        for run, changed in zip(runs, pool.map(score, runs)):
            if changed:
                print(f"scored {run}", flush=True)


if __name__ == "__main__":
    main()
