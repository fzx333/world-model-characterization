"""RQ3 phase B post-run checks: paired comparisons not in `fidelity_pairs.csv`, by lap, and traced kept sets
vs the simulation.

Pairs: `--pair "gap_scene_k3:5-sink_window:3"` (kind:budget - kind:budget, kinds as `analysis/rq3_retention.py`
labels them). For each: mean, bootstrap 95% CI and scenes where the first is closer, over chunks `--late-from`..end
and `--common-from`..end, and the mean per lap. Uses the analysis module's own loading, labels and bootstrap, so a
pair that is also in `fidelity_pairs.csv` reproduces it exactly (check one before quoting the others).

Traces: `--trace-policy <tag>` (repeatable) rebuilds each run's policy from its traced parameters, simulates it
(`simulate_kept.py`) and counts chunks whose traced `ctx_chunks` differ from the simulation (should be 0), plus how
many chunks' kept sets differ across scenes and the distinct sets at the last chunk.

    python scripts/rq3/check_runs.py --pair "gap_scene_k3:5-sink_window:3" \\
        --trace-policy coverage-k3-per_sceneTrue-sink1-spreadgap-window1

Defaults are the rq2 loops' (workloads starting `rq2_loop`, laps of `--lap` chunks, bootstrap CI). Other sets: e.g.
the out-and-back scenes (stage 11), by leg segment instead of lap and with a t CI (5 scenes):

    python scripts/rq3/check_runs.py --runs runs/rq3_retention_oab --workloads rq2_oab --late-from 141 \\
        --segments 1,41,141 --ci t --pair "gap_scene:9-sink_window:9"

All 20 out-and-back scenes (stage 15): `--workloads rq2_oab,rq3_oab`; the 15 new ones: `--workloads rq3_oab`.
`--seeds` (stage 16): the session seeds, comma-separated (default 0); with several, a scene's value is the mean over its
seeds and only policies run in every (scene, seed) session count, as `analysis/rq3_retention.py --seeds`. Traces are
checked per session (scene, seed), simulated with the session seed.

Used for the starred rows and by-lap / by-segment means of stages 8-15 in docs/results/rq3.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wmh.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_retention as r  # noqa: E402
from load import load_fidelity, load_traces  # noqa: E402
from simulate_kept import simulate  # noqa: E402


def fidelity(runs: Path, baseline: Path, model: str, workloads: str | list[str] = "rq2_loop",
             seeds: list[int] = (0,)) -> pd.DataFrame:
    base, new = load_fidelity(baseline), load_fidelity(runs)
    new, _ = r.split_repeats(new, base)
    f = pd.concat([base, new], ignore_index=True)
    f = f[(f.ref_seed == f.seed) & (f.ref_policy == f.model.map(r.REF_POLICY)) & f.seed.isin(list(seeds))]
    f = r.common_chunks(r.complete_policies(r.prepare(f, workloads, [model]), list(seeds)))
    return f


def pairs(f: pd.DataFrame, specs: list[str], late_from: int, common_from: int, lap: int,
          segments: list[int] | None = None, ci: str = "boot") -> None:
    """By lap of `lap` chunks from chunk 1, or by segments starting at `segments` (e.g. 1, 41, 141)."""
    if segments:
        seg = lambda d: np.searchsorted(segments, d.chunk, side="right")
    else:
        seg = lambda d: (d.chunk - 1) // lap + 1
    f = f[f.chunk >= 1].assign(lap=seg)
    win = {w: r.scene_means(f, w).set_index(["kind", "budget", "workload"]).lpips.unstack(["kind", "budget"])
           for w in (late_from, common_from)}    # per scene; with several seeds the mean of the per-seed means
    laps = (f.groupby(["kind", "budget", "workload", "lap", "seed"]).lpips.mean()
            .groupby(["kind", "budget", "workload", "lap"]).mean().unstack(["kind", "budget"]))
    for spec in specs:
        a, b = ((k, float(v)) for k, v in (x.rsplit(":", 1) for x in spec.split("-", 1)))
        if a not in laps.columns or b not in laps.columns:
            print(f"{spec}: no runs for {a if a not in laps.columns else b}")
            continue
        parts = []
        for w, piv in win.items():
            x = (piv[a] - piv[b]).dropna()
            lo, hi = r.interval(x.values, ci)
            parts.append(f"chunks {w}+ {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {int((x < 0).sum())}/{len(x)}")
        by_lap = (laps[a] - laps[b]).groupby("lap").mean()
        print(f"{a[0]} {a[1]:g} - {b[0]} {b[1]:g}: {'; '.join(parts)}; by {'segment' if segments else 'lap'} "
              + " / ".join(f"{v:+.3f}" for v in by_lap.values))


def traces(runs: Path, tags: list[str]) -> None:
    t = load_traces(runs)
    for tag in tags:
        g = t[t.policy == tag]
        if g.empty:
            print(f"{tag}: no traces")
            continue
        row = g.iloc[0]
        cfg = {k.removeprefix("policy_"): v for k, v in row.items()
               if k.startswith("policy_") and not (isinstance(v, float) and np.isnan(v))}
        cfg = {k: int(v) if isinstance(v, float) and float(v).is_integer() else v for k, v in cfg.items()}
        bad, kept = 0, {}
        for (wl, seed), s in g.groupby(["workload", "seed"]):
            try:
                sim = simulate(cfg, wl, int(seed), int(s.chunk_idx.max()) + 1)
            except ValueError as e:     # e.g. view_overlap rank overlap: needs poses
                print(f"{tag}: not simulated ({e})")
                break
            kept[wl, seed] = {int(c): tuple(x) for c, x in zip(s.chunk_idx, s.ctx_chunks)}
            bad += sum(list(x) != sim[int(c)] for c, x in zip(s.chunk_idx, s.ctx_chunks))
        if not kept:
            continue
        common = sorted(set.intersection(*(set(v) for v in kept.values())))
        differ = sum(len({kept[w][c] for w in kept}) > 1 for c in common)
        print(f"{tag} ({cfg}): {len(kept)} sessions, {len(common)} chunks; {bad} chunks differ from the simulation;"
              f" kept sets differ across scenes at {differ}, {len({kept[w][common[-1]] for w in kept})} distinct"
              f" at chunk {common[-1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=PROJECT_ROOT / "runs/rq3_retention")
    ap.add_argument("--baseline-runs", type=Path, default=PROJECT_ROOT / "runs/rq2_sweep")
    ap.add_argument("--model", default="matrixgame")
    ap.add_argument("--pair", action="append", default=[], help='"kind:budget-kind:budget" (repeatable)')
    ap.add_argument("--trace-policy", action="append", default=[], help="policy tag (repeatable)")
    ap.add_argument("--late-from", type=int, default=45)
    ap.add_argument("--common-from", type=int, default=18)
    ap.add_argument("--lap", type=int, default=20)
    ap.add_argument("--segments", default=None, help="comma-separated segment starts instead of laps, e.g. 1,41,141")
    ap.add_argument("--workloads", default="rq2_loop", help="workload name prefix(es) of the set, comma-separated")
    ap.add_argument("--ci", choices=["boot", "t"], default="boot")
    ap.add_argument("--seeds", default="0", help="session seeds, comma-separated (stage 16)")
    args = ap.parse_args()
    if args.pair:
        segments = [int(x) for x in args.segments.split(",")] if args.segments else None
        seeds = [int(x) for x in args.seeds.split(",")]
        pairs(fidelity(args.runs, args.baseline_runs, args.model, args.workloads.split(","), seeds), args.pair, args.late_from,
              args.common_from, args.lap, segments, args.ci)
    if args.trace_policy:
        traces(args.runs, args.trace_policy)


if __name__ == "__main__":
    main()
