"""RQ3 phase B: simulate a retention policy's kept sets from the policy alone, before any GPU run.

Replays `select` chunk by chunk for every workload of an experiment, as the runner does: irreversibly, the cache
before chunk t is what was kept before chunk t - 1 plus chunk t - 1; with `readmit: true`, every past chunk. The
kept set for chunk t is what the run traces as `ctx_chunks` at chunk t, so the post-run check
(`scripts/rq3/check_runs.py --trace-policy`) compares the two exactly. Pose-free policies only (`sink_window`,
`coverage`, `view_overlap rank: random`); `view_overlap rank: overlap` needs workload poses and is refused.

Per policy, over chunks `--late-from`..last (the stats of `analysis/rq3_retention.py`'s retention_slots.csv):
`dist_to_kept_mean` (mean over past chunks of the distance to the nearest kept chunk; scene range), median age of
the k slots (kept chunks other than 0 and the window), median age of the youngest k slot (how far back the context
continues behind the window; stage 13), share of chunks keeping c-lap / any of c-lap-2..c-lap+2 /
c-2*lap (`--lap 0`, paths without laps: instead, over chunks with a same-pose chunk >= 16 chunks earlier (the
workload's revisit pairs), the share keeping one of them / one within ±2 and the mean distance from the nearest of them to the
kept set, as `retention_slots.csv` with `lap: null`), the number of chunks at which kept sets differ across scenes,
distinct kept sets at the last chunk, the first scene's last kept set, and for `coverage spread: gap` the steps with
an equal-gap tie (fixed schedule).

    python scripts/rq3/simulate_kept.py \\
        --policy '{"name": "sink_window", "sink": 1, "window": 4}' \\
        --policy '{"name": "coverage", "sink": 1, "window": 1, "k": 3, "spread": "gap", "per_scene": true}'

The defaults (61 chunks, 20-chunk laps, late window 45-60) are the rq2 loops'. Other paths need their own, e.g. the
out-and-back scenes (stage 11):

    python scripts/rq3/simulate_kept.py --exp configs/experiments/rq3_retention_oab.yaml \\
        --chunks 241 --late-from 141 --lap 0 --policy '{"name": "sink_window", "sink": 1, "window": 8}'

`--workloads` keeps only the experiment's workloads with these name prefixes (comma-separated; stage 15: `rq2_oab`
= the 5 scenes of stages 11-14, `rq3_oab` = the 15 new ones).

Used for the stage 8-15 predictions in docs/results/rq3.md (stage 10: reproduces stage 9's `gap_scene` 5 row).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from wmh.config import PROJECT_ROOT
from wmh.core.adapter import ChunkMeta
from wmh.policies import build_policy
from wmh.policies.sink_window import sink_window_slots

sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
from rq3_retention import earlier_same_pose, revisit_stats  # noqa: E402


def _cache(idx) -> list[ChunkMeta]:
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100) for i in idx]


def simulate(cfg: dict, workload: str, seed: int = 0, chunks: int = 61) -> dict[int, list[int]]:
    """{chunk t: kept set used to generate chunk t} for t = 0..chunks-1 (chunk 0 has no context)."""
    cfg = dict(cfg)
    readmit = bool(cfg.pop("readmit", False))
    p = build_policy(cfg)
    p.reset(SimpleNamespace(name=workload, poses=None), seed=seed)   # pose-free policies only
    kept, out = [], {0: []}
    for t in range(1, chunks):
        kept = p.select(_cache(range(t) if readmit else kept + [t - 1]), t)
        out[t] = kept
    return out


def gap_ties(cfg: dict, chunks: int = 61) -> int:
    """Steps at which the fixed-schedule `coverage spread: gap` thinning meets an equal smallest gap."""
    det = {k: v for k, v in cfg.items() if k != "per_scene"}
    hist, ties = simulate(det, "-", chunks=chunks), 0
    for t in range(1, chunks):
        fixed, older = sink_window_slots(_cache(hist[t - 1] + [t - 1]), cfg.get("sink", 1), cfg["window"])
        keep, fx, tie = list(older), sorted(fixed), False
        while len(keep) > cfg["k"]:
            pts = sorted([-1, t, *fx, *keep])
            pos = {c: i for i, c in enumerate(pts)}
            gaps = [pts[pos[c] + 1] - pts[pos[c] - 1] for c in keep]
            tie |= sum(g == min(gaps) for g in gaps) > 1
            keep.pop(int(np.argmin(gaps)))
        ties += tie
    return ties


def stats(hists: dict[str, dict[int, list[int]]], window: int, late_from: int, lap: int | None) -> dict:
    """`lap` None: same-pose stats from each workload's revisit pairs instead of the one-lap-back ones."""
    ages, young, dist, scene_dist, n, rev = [], [], [], [], 0, []
    lap1 = near = lap2 = 0
    for wl, h in hists.items():
        same_pose = earlier_same_pose(wl) if lap is None else {}
        d_s = []
        for c in range(late_from, len(h)):
            kept = h[c]
            k_ages = [c - j for j in kept if j != 0 and j < c - window]
            ages += k_ages
            young += [min(k_ages)] if k_ages else []
            d = float(np.abs(np.arange(c)[:, None] - np.asarray(kept)[None]).min(1).mean())
            dist.append(d)
            d_s.append(d)
            if lap is not None:
                lap1 += (c - lap) in kept
                near += any(c - lap + x in kept for x in range(-2, 3))
                lap2 += (c - 2 * lap) in kept
            elif c in same_pose:
                rev.append(revisit_stats(kept, same_pose[c]))
            n += 1
        scene_dist.append(np.mean(d_s))
    last = max(next(iter(hists.values())))
    r = np.array(rev, float).reshape(-1, 3)
    return {"revisit_chunks": len(r), "keeps_same_pose": r[:, 0].mean() if len(r) else np.nan,
            "keeps_same_pose±2": r[:, 1].mean() if len(r) else np.nan,
            "same_pose_dist": r[:, 2].mean() if len(r) else np.nan,
"dist_to_kept_mean": np.mean(dist), "dist_lo": min(scene_dist), "dist_hi": max(scene_dist),
            "k_age_median": float(np.median(ages)) if ages else np.nan,
            "k_youngest_median": float(np.median(young)) if young else np.nan,
            "keeps_c-lap": lap1 / n, "keeps_near_c-lap": near / n, "keeps_c-2lap": lap2 / n,
            "chunks_differ": sum(len({tuple(h[t]) for h in hists.values()}) > 1 for t in range(1, last + 1)),
            "distinct_last": len({tuple(h[last]) for h in hists.values()}),
            "first_scene_last": next(iter(hists.values()))[last]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", required=True, help="policy config as JSON (repeatable)")
    ap.add_argument("--exp", type=Path, default=Path("configs/experiments/rq3_retention.yaml"),
                    help="experiment whose workload names seed the per-scene RNGs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=61)
    ap.add_argument("--late-from", type=int, default=45)
    ap.add_argument("--lap", type=int, default=20, help="chunks per lap; 0 = no laps (same-pose stats)")
    ap.add_argument("--workloads", default="", help="only workloads with these name prefixes, comma-separated")
    args = ap.parse_args()
    exp = args.exp if args.exp.is_absolute() else PROJECT_ROOT / args.exp
    workloads = [w for w in yaml.safe_load(exp.read_text())["workloads"]
                 if w.startswith(tuple(args.workloads.split(",")) if args.workloads else "")]
    for raw in args.policy:
        cfg = json.loads(raw)
        hists = {w: simulate(cfg, w, args.seed, args.chunks) for w in workloads}
        s = stats(hists, cfg.get("window", 0), args.late_from, args.lap or None)
        slots = (f"keeps c-{args.lap} {s['keeps_c-lap']:.0%} / c-{args.lap}±2 {s['keeps_near_c-lap']:.0%}"
                 f" / c-{2 * args.lap} {s['keeps_c-2lap']:.0%}" if args.lap else
                 f"over {s['revisit_chunks']} chunks with a same-pose chunk >= 16 back: keeps one"
                 f" {s['keeps_same_pose']:.0%} / one ±2 {s['keeps_same_pose±2']:.0%}, nearest of them"
                 f" {s['same_pose_dist']:.1f} chunks from the kept set")
        print(f"{raw}\n  dist_to_kept_mean {s['dist_to_kept_mean']:.2f} ({s['dist_lo']:.2f}-{s['dist_hi']:.2f})"
              f"  k age median {s['k_age_median']:.1f} (youngest {s['k_youngest_median']:.1f})  {slots}"
              f"\n  kept sets differ across scenes at {s['chunks_differ']} of {args.chunks - 1} chunks,"
              f" {s['distinct_last']} distinct at the last; first scene's last: {s['first_scene_last']}")
        if cfg.get("name") == "coverage" and cfg.get("spread") == "gap" and not cfg.get("readmit"):
            print(f"  fixed schedule: equal-gap tie at {gap_ties(cfg, args.chunks)} of {args.chunks - 1} steps")


if __name__ == "__main__":
    main()
