"""RQ3 phase B, gate 0b: which chunks would `view_overlap` keep, offline, before any GPU run.

    python analysis/rq3_selection.py runs/rq3_attention --out figures/rq3_selection
    python scripts/make_figures.py --only rq3_selection

Runs the real policies (`wmh/policies`) chunk by chunk on the commanded poses of the phase A loops,
at the phase B budgets (B kept chunks: `sink_window` 1 + (B-1) vs `view_overlap` 1 + w + k), and
scores each kept set with the phase A attention mass (`runs` = the phase A capture runs; mass with the
model's full context, so these are coverages *before* eviction redistributes it, as in phase A (2)).

Policies per budget:
  sink_window    chunk 0 + the B-1 most recent
  view_overlap   chunk 0 + w recent + the k older cached chunks that overlap the upcoming view most;
                 irreversible, as the adapters evict (an evicted chunk never returns)
  readmit        the same choice made from all of history each chunk (needs host offload; stage 2)
  random         chunk 0 + w recent + k older chunks at random, irreversible (mean of RANDOM_SEEDS)
  oracle         the B past chunks with the most phase A mass (the best any policy could keep)

Per (model, workload, budget, chunk c > B):
  coverage       share of the past-chunk mass (phase A, layer mean, denoise) the kept set holds.
                 LingBot's phase A context was 1 + 32, so its coverage uses chunks c <= 33 only (where
                 that context is the full history); Matrix-Game (`full`) all chunks.
  pick_overlap   mean FOV overlap of the k "extra" chunks with the upcoming view (for sink_window: the
                 k oldest of its recent chunks, i.e. the ones view_overlap would replace)
  differs        share of view_overlap's k picks that sink_window does not keep at the same budget
  lost           share of readmit's k picks the irreversible cache had already evicted
LingBot, rotation loops: picks from commanded vs estimated poses (camera scorer on the clean 1 + 32
run, `ref_runs`): Jaccard of the readmit picks, and the estimated-pose overlap of each.

  selection.png          coverage vs budget; how often view_overlap differs / readmit was lost
  selection_summary.csv  scene mean (then mean over scenes) per model x budget x policy
  selection_chunks.csv   per chunk
  selection_poses.csv    LingBot commanded vs estimated picks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_traces
from rq2_pareto import MODEL_COLORS
from rq3_attention import SHORT, chunk_poses, mass_table
from style import LINE, TEXT, TEXT_2

from wmh.config import PROJECT_ROOT, workload_path
from wmh.core.adapter import ChunkMeta
from wmh.eval.camera import rotation_only
from wmh.policies import build_policy
from wmh.workloads.schema import Workload

MODELS = ["lingbot", "matrixgame"]
BUDGETS = {5: (2, 2), 9: (4, 4), 17: (8, 8)}     # B: (window, k) of view_overlap; sink 1 throughout
RANDOM_SEEDS = range(10)
LINGBOT_EXACT = 33     # LingBot phase A context (1 + 32) is the full history up to chunk 33
POLICIES = ["sink_window", "view_overlap", "readmit", "random", "oracle"]


def _metas(idx) -> list[ChunkMeta]:
    return [ChunkMeta(idx=int(i), num_tokens=1, nbytes=1) for i in idx]


def _poses_wl(wl: Workload, poses: np.ndarray | None = None) -> Workload:
    """`wl` with its poses replaced (e.g. by estimated ones), for `policy.reset`."""
    if poses is None:
        return wl
    return Workload(name=wl.name, source=wl.source, init_image=wl.init_image, prompt=wl.prompt,
                    chunk_actions=wl.chunk_actions, poses=[p.reshape(-1).tolist() for p in poses])


def simulate(wl: Workload, budget: int, poses: np.ndarray | None = None) -> dict[str, dict[int, list[int]]]:
    """{policy: {c: kept idx before generating chunk c}} for c in 1..n-1 (`oracle` excluded)."""
    w, k = BUDGETS[budget]
    n = wl.num_chunks
    sw = build_policy({"name": "sink_window", "sink": 1, "window": budget - 1})
    vo = build_policy({"name": "view_overlap", "sink": 1, "window": w, "k": k})
    vo.reset(_poses_wl(wl, poses), 0)
    out = {p: {} for p in ("sink_window", "view_overlap", "readmit")}
    cache = []
    for c in range(1, n):
        cache = vo.select(_metas(cache + [c - 1]), c)
        out["view_overlap"][c] = cache
        out["readmit"][c] = vo.select(_metas(range(c)), c)
        out["sink_window"][c] = sw.select(_metas(range(c)), c)
    for s in RANDOM_SEEDS:
        rnd = build_policy({"name": "view_overlap", "sink": 1, "window": w, "k": k, "rank": "random"})
        rnd.reset(wl, s)
        cache = []
        for c in range(1, n):
            cache = rnd.select(_metas(cache + [c - 1]), c)
            out.setdefault(f"random{s}", {})[c] = cache
    return out


def _extra(kept: list[int], c: int, w: int) -> list[int]:
    """The chunks beyond chunk 0 and the w most recent."""
    return [i for i in kept if i != 0 and i < c - w]


def chunk_rows(model: str, wl: Workload, budget: int, sel: dict, mass: dict, scorer) -> list[dict]:
    w, k = BUDGETS[budget]
    rows = []
    for c in range(budget + 1, wl.num_chunks):
        m = mass.get(c)
        exact = m is not None and (model != "lingbot" or c <= LINGBOT_EXACT)
        total = sum(m.values()) if exact else np.nan
        cov = lambda s: sum(m.get(i, 0.0) for i in s) / total if exact else np.nan
        ov = lambda s: float(np.mean(scorer.scores(s, c))) if s else np.nan
        sw, vo, re = sel["sink_window"][c], sel["view_overlap"][c], sel["readmit"][c]
        sw_extra = sorted(i for i in sw if i != 0)[:k]           # the k oldest of sink_window's recent chunks
        vo_x, re_x = _extra(vo, c, w), _extra(re, c, w)
        rnd = [sel[f"random{s}"][c] for s in RANDOM_SEEDS]
        oracle = sorted(m, key=m.get, reverse=True)[:budget] if exact else []
        base = {"model": model, "workload": wl.name, "budget": budget, "chunk": c}
        for pol, kept, extra in (("sink_window", sw, sw_extra), ("view_overlap", vo, vo_x), ("readmit", re, re_x)):
            rows.append({**base, "policy": pol, "coverage": cov(kept), "pick_overlap": ov(extra),
                         "differs": np.mean([i not in sw for i in vo_x]) if pol == "view_overlap" and vo_x else np.nan,
                         "lost": np.mean([i not in vo for i in re_x]) if pol == "readmit" and re_x else np.nan})
        rows.append({**base, "policy": "random", "coverage": np.mean([cov(r) for r in rnd]),
                     "pick_overlap": np.nanmean([ov(_extra(r, c, w)) for r in rnd]), "differs": np.nan, "lost": np.nan})
        rows.append({**base, "policy": "oracle", "coverage": cov(oracle) if exact else np.nan,
                     "pick_overlap": np.nan, "differs": np.nan, "lost": np.nan})
    return rows


def pose_rows(wl: Workload, est: np.ndarray, budget: int) -> list[dict]:
    """LingBot rotation loop: readmit picks from commanded vs estimated poses, both scored on the estimate."""
    w, k = BUDGETS[budget]
    cmd, cam = simulate(wl, budget)["readmit"], simulate(wl, budget, est)["readmit"]
    scorer = build_policy({"name": "view_overlap", "sink": 1, "window": w, "k": k})
    scorer.reset(_poses_wl(wl, est), 0)
    rows = []
    for c in range(budget + 1, wl.num_chunks):
        a, b = set(_extra(cmd[c], c, w)), set(_extra(cam[c], c, w))
        rows.append({"workload": wl.name, "budget": budget, "chunk": c, "jaccard": len(a & b) / len(a | b),
                     "est_overlap_cmd_picks": float(np.mean(scorer.scores(sorted(a), c))),
                     "est_overlap_est_picks": float(np.mean(scorer.scores(sorted(b), c)))})
    return rows


def summarize(ch: pd.DataFrame) -> pd.DataFrame:
    cols = ["coverage", "pick_overlap", "differs", "lost"]
    s = ch.groupby(["model", "budget", "policy", "workload"])[cols].mean()
    out = s.groupby(["model", "budget", "policy"])[cols].mean()
    out["scenes"] = s.groupby(["model", "budget", "policy"]).size()
    return out.reset_index()


def plot(summ: pd.DataFrame, title: str, out: Path) -> Path:
    models = [m for m in MODELS if m in set(summ.model)]
    fig, axes = style.subplots(2, len(models), figsize=(5 * len(models), 7.6), squeeze=False)
    dash, dot = (0, (4, 3)), (0, (1, 2))
    spec = {"oracle": (TEXT_2, dot, 1.2), "readmit": (None, dash, 2), "view_overlap": (None, "-", 2),
            "random": (TEXT_2, (0, (6, 2, 1, 2)), 1.5), "sink_window": (TEXT_2, dash, 2)}
    for j, model in enumerate(models):
        d = summ[summ.model == model]
        ax = axes[0, j]
        exact = " (chunks <= 33)" if model == "lingbot" else ""
        style.panel_title(ax, f"{SHORT[model]} · past-chunk mass kept{exact}")
        for pol, (color, ls, lw) in spec.items():
            p = d[d.policy == pol].sort_values("budget")
            ax.plot(p.budget, p.coverage, color=color or MODEL_COLORS[model], linestyle=ls, linewidth=lw,
                    solid_capstyle="round", marker="o", markersize=4)
        ax.set_xticks(list(BUDGETS))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Chunks kept (budget B)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("Share of phase A past-chunk mass", fontsize=9, color=TEXT_2)
        ax = axes[1, j]
        style.panel_title(ax, f"{SHORT[model]} · how different are the picks?")
        for col, pol, ls in (("differs", "view_overlap", "-"), ("lost", "readmit", dash)):
            p = d[d.policy == pol].sort_values("budget")
            ax.plot(p.budget, p[col], color=MODEL_COLORS[model], linestyle=ls, **{k: v for k, v in LINE.items()},
                    marker="o", markersize=4)
        ax.set_xticks(list(BUDGETS))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Chunks kept (budget B)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("Share of the k view picks", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, **LINE),
               plt.Line2D([], [], color=TEXT, linestyle=dash, linewidth=2),
               plt.Line2D([], [], color=TEXT_2, linestyle=dash, linewidth=2),
               plt.Line2D([], [], color=TEXT_2, linestyle=(0, (6, 2, 1, 2)), linewidth=1.5),
               plt.Line2D([], [], color=TEXT_2, linestyle=dot, linewidth=1.2)]
    labels = ["view_overlap (top: mass kept; bottom: picks sink_window doesn't keep)",
              "readmit (top: mass kept; bottom: picks already evicted)",
              "sink_window", "random older chunks", "oracle top-B by mass"]
    return style.finish(fig, title, handles, labels, out, ncol=2)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def make(runs: Path, out: Path, phase: str = "denoise", ref_runs: str = "runs/rq2_sweep") -> list[Path]:
    traces = load_traces(runs)
    if traces.empty or "extra" not in traces:
        return []
    traces = traces[(traces["mode"] == "instrumented") & traces.model.isin(MODELS)]
    m, _ = mass_table(traces, phase)
    if m.empty:
        return []
    past = m[m.role == "past"]
    mass = {key: dict(zip(g.key, g.mass)) for key, g in past.groupby(["model", "workload", "chunk"])}
    policy_of = traces.groupby(["model", "workload"]).policy.first().to_dict()

    rows, prow = [], []
    for (model, wl_name), pol in sorted(policy_of.items()):
        wl = Workload.load(workload_path(wl_name))
        by_c = {c: v for (mm, w, c), v in mass.items() if mm == model and w == wl_name}
        for budget, (w, k) in BUDGETS.items():
            scorer = build_policy({"name": "view_overlap", "sink": 1, "window": w, "k": k})
            scorer.reset(wl, 0)
            rows += chunk_rows(model, wl, budget, simulate(wl, budget), by_c, scorer)
            if model == "lingbot" and rotation_only(wl.chunk_actions):
                f = _abs(ref_runs) / model / wl_name / pol / "clean-seed0" / "eval.json"
                est, _ = chunk_poses(model, wl, json.loads(f.read_text()) if f.exists() else {})
                if est is not None:
                    prow += pose_rows(wl, est, budget)

    out.mkdir(parents=True, exist_ok=True)
    ch = pd.DataFrame(rows)
    summ = summarize(ch)
    written = []
    for df, name in ((ch, "selection_chunks.csv"), (summ, "selection_summary.csv")):
        df.to_csv(out / name, index=False, float_format="%.4f")
        written.append(out / name)
    if prow:
        pr = pd.DataFrame(prow)
        pr.groupby(["budget", "workload"]).mean(numeric_only=True).groupby("budget").mean() \
            .drop(columns="chunk").reset_index().to_csv(out / "selection_poses.csv", index=False, float_format="%.4f")
        written.append(out / "selection_poses.csv")
    gpu = traces.gpu.mode().iloc[0]
    written.append(plot(summ, f"RQ3 phase B gate 0b · offline selection on commanded poses (phase A mass, {gpu})",
                        out / "selection.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_selection"))
    ap.add_argument("--ref-runs", default="runs/rq2_sweep")
    args = ap.parse_args()
    for f in make(args.root, args.out, ref_runs=args.ref_runs):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
