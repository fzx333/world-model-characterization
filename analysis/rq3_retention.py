"""RQ3 phase B: fidelity to the full-history session vs retained budget, per policy.

    python analysis/rq3_retention.py runs/rq2_sweep --out figures/rq3_retention
    python scripts/make_figures.py --only rq3_retention

Reads the `fidelity` scorer (`wmh/eval/fidelity.py`, `analysis/load.py: load_fidelity`): per chunk, LPIPS
between a run's chunk-end frame and the same session (model, workload, seed) under the reference policy
(LingBot `sink_window` 1 + 32, Matrix-Game `full`). `runs` plus `baseline_runs` (the `rq2_sweep` budgets)
are pooled, so phase B policies sit on the `sink_window` curve. Loops only (every chunk has a keyframe).

Budget = past chunks kept: `sink_window` 1 + w, `view_overlap` 1 + w + k, Matrix-Game `native` 1 (its
previous chunk), `full` / LingBot `native` all of them (LingBot's OOM at chunk 38, so only chunks 34-37
differ from the 1 + 32 reference).

Summary per (model, policy), in two chunk windows (`chunks` column): `common_from`..60 (the same chunks for
every budget; 18 = after the largest phase B budget, 17, starts evicting) and `late_from`..60 (after every
budget has diverged, so a larger budget's later onset doesn't count; the phase B decision window). Per scene
the mean LPIPS over the window, then mean and bootstrap 95% CI over scenes. Floor: the phase A capture replays
(`floor_runs`, same latents) against their clean twins: 0 for LingBot (bit-exact), Matrix-Game's VAE decode
noise between processes.

Runs in `runs` that repeat a `baseline_runs` session (same model, workload, policy, seed: the stage 1
regression runs) are left out of the analysis, the baseline's copy is used; scored against that copy
(`evaluate.py --ref-policy <model>=<their tag>`) they go into `fidelity_regression.csv` instead.

  fidelity.png            LPIPS to the reference per chunk (one line per budget); late-window mean vs budget
                          with phase B policies on the `sink_window` curve; and (phase B) the per-chunk paired
                          difference to `sink_window` at the same budget
  fidelity_summary.csv    per window x model x policy: budget, mean / CI / scene IQR, onset (first chunk >
                          `onset_lpips`), and for phase B policies the equivalent `sink_window` budget (where
                          their mean falls on the `sink_window` curve, log-interpolated)
  fidelity_pairs.csv      per window: paired differences between neighbouring `sink_window` budgets, each
                          `view_overlap` / `random` vs `sink_window` at the same budget, `view_overlap` vs `random`
  fidelity_floor.csv      per model: LPIPS / PSNR of the capture replays vs their clean twins
  fidelity_regression.csv per repeated session: LPIPS / PSNR to its baseline copy (max over chunks)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_fidelity
from matplotlib.colors import to_rgb
from rq2_pareto import MODEL_COLORS
from rq3_attention import SHORT
from style import LINE, SURFACE, TEXT, TEXT_2

from wmh.config import PROJECT_ROOT
from wmh.eval.fidelity import REF_POLICY

MODELS = ["lingbot", "matrixgame"]
N_CHUNKS = 61
BOOT = 2000


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def budget(row) -> float:
    """Past chunks kept (NaN = unbounded)."""
    name = row.policy_name
    if name == "sink_window":
        return 1 + row.policy_window
    if name == "view_overlap":
        return 1 + row.policy_window + row.policy_k
    if name == "native" and row.model == "matrixgame":
        return 1
    return np.nan


def label(row) -> str:
    if row.policy_name == "view_overlap":
        rank = getattr(row, "policy_rank", None)
        return "random" if rank == "random" else "view_overlap"
    return row.policy_name


def boot_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (BOOT, len(x))).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def prepare(f: pd.DataFrame) -> pd.DataFrame:
    f = f[f.model.isin(MODELS) & f.workload.str.startswith("rq2_loop") & (f["mode"] == "clean")].copy()
    if f.empty:
        return f
    runs = f.drop_duplicates("policy").set_index("policy")
    f["budget"] = f.policy.map({p: budget(r) for p, r in zip(runs.index, runs.itertuples())})
    f["kind"] = f.policy.map({p: label(r) for p, r in zip(runs.index, runs.itertuples())})
    return f


def scene_means(f: pd.DataFrame, first: int) -> pd.DataFrame:
    g = f[f.chunk >= first]
    return g.groupby(["model", "kind", "policy", "budget", "workload"], dropna=False).lpips.mean().reset_index()


def equivalent_budget(summ: pd.DataFrame) -> pd.Series:
    """For phase B rows: the `sink_window` budget with the same mean LPIPS, interpolated in log2 budget
    between neighbouring `sink_window` budgets (NaN outside the curve or where it isn't monotone)."""
    out = pd.Series(np.nan, index=summ.index)
    for model, s in summ.groupby("model"):
        sw = s[s.kind == "sink_window"].dropna(subset=["budget"]).sort_values("budget")
        x, y = np.log2(sw.budget.values), sw.lpips_mean.values
        if len(sw) < 2 or np.any(np.diff(y) >= 0):
            continue
        for i, r in s[s.kind.isin(["view_overlap", "random"])].iterrows():
            if y[-1] <= r.lpips_mean <= y[0]:
                out[i] = 2 ** np.interp(-r.lpips_mean, -y, x)
    return out


def summary(f: pd.DataFrame, sm: pd.DataFrame, onset_lpips: float) -> pd.DataFrame:
    on = f[f.lpips > onset_lpips].groupby(["model", "policy", "workload"]).chunk.min()
    rows = []
    for (model, kind, pol, b), g in sm.groupby(["model", "kind", "policy", "budget"], dropna=False):
        lo, hi = boot_ci(g.lpips.values)
        o = on.reindex(pd.MultiIndex.from_product([[model], [pol], g.workload]))
        rows.append({"model": model, "kind": kind, "policy": pol, "budget": b, "scenes": len(g),
                     "lpips_mean": g.lpips.mean(), "ci_lo": lo, "ci_hi": hi,
                     "q25": g.lpips.quantile(.25), "q75": g.lpips.quantile(.75),
                     "onset_median": float(np.nanmedian(o.values)) if o.notna().any() else np.nan,
                     "scenes_diverged": int(o.notna().sum())})
    return pd.DataFrame(rows).sort_values(["model", "kind", "budget"])


def pairs(sm: pd.DataFrame) -> pd.DataFrame:
    """Paired (per scene) differences: neighbouring sink_window budgets, and phase B policies vs
    sink_window at the same budget. diff = a - b; negative = a closer to the reference."""
    rows = []
    for model, d in sm.groupby("model"):
        piv = d.pivot_table(index="workload", columns=["kind", "budget"], values="lpips")
        sw = sorted(b for k, b in piv.columns if k == "sink_window")
        comps = [(("sink_window", a), ("sink_window", b)) for a, b in zip(sw, sw[1:])]
        comps += [((k, b), ("sink_window", b)) for k, b in piv.columns
                  if k in ("view_overlap", "random") and ("sink_window", b) in piv.columns]
        comps += [(("view_overlap", b), ("random", b)) for k, b in piv.columns
                  if k == "view_overlap" and ("random", b) in piv.columns]
        for a, b in comps:
            x = (piv[a] - piv[b]).dropna()
            lo, hi = boot_ci(x.values)
            rows.append({"model": model, "a": f"{a[0]} {a[1]:g}", "b": f"{b[0]} {b[1]:g}", "scenes": len(x),
                         "diff_mean": x.mean(), "ci_lo": lo, "ci_hi": hi, "a_closer": int((x < 0).sum())})
    return pd.DataFrame(rows)


def chunk_diffs(f: pd.DataFrame) -> pd.DataFrame:
    """Per chunk: paired (per scene) LPIPS difference of each phase B policy to `sink_window` at the same
    budget, mean and bootstrap 95% CI over scenes."""
    rows = []
    for (model, kind, b), g in f[f.kind.isin(["view_overlap", "random"])].groupby(["model", "kind", "budget"]):
        sw = f[(f.model == model) & (f.kind == "sink_window") & (f.budget == b)]
        if sw.empty:
            continue
        d = (g.pivot_table(index="chunk", columns="workload", values="lpips")
             - sw.pivot_table(index="chunk", columns="workload", values="lpips"))
        for c, x in d.iterrows():
            lo, hi = boot_ci(x.values)
            rows.append({"model": model, "kind": kind, "budget": b, "chunk": c, "diff_mean": x.mean(),
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def split_repeats(new: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`new` without the sessions `base` also has (model, workload, policy, seed), and those sessions'
    rows scored against their own copy in `base` (the regression check)."""
    key = ["model", "workload", "policy", "seed"]
    if new.empty or base.empty:
        return new, new.iloc[:0]
    rep = new.set_index(key).index.isin(base.set_index(key).index)
    same = new.ref.str.split("/").str[0].eq(base.experiment.iloc[0]) & (new.ref_policy == new.policy)
    return new[~rep], new[rep & same]


def regression_table(reg: pd.DataFrame) -> pd.DataFrame:
    if reg.empty:
        return reg
    return reg.groupby(["model", "workload", "policy", "ref"]).agg(
        chunks=("chunk", "nunique"), lpips_mean=("lpips", "mean"), lpips_max=("lpips", "max"),
        identical=("psnr", lambda p: float(np.isinf(p).mean())), psnr_min=("psnr", "min")).reset_index()


def floor_table(root: Path) -> pd.DataFrame:
    f = load_fidelity(root) if root.exists() else pd.DataFrame()
    if f.empty:
        return f
    f = f[f.model.isin(MODELS) & (f["mode"] == "instrumented") & (f.ref_seed == f.seed)]
    return f.groupby("model").agg(runs=("workload", "nunique"), lpips_mean=("lpips", "mean"),
                                  lpips_max=("lpips", "max"), identical=("psnr", lambda p: float(np.isinf(p).mean())),
                                  psnr_min=("psnr", "min")).reset_index()


def _shade(color: str, t: float) -> tuple:
    """`color` mixed toward the surface: t = 1 full color, 0 surface."""
    c, s = np.array(to_rgb(color)), np.array(to_rgb(SURFACE))
    return tuple(s + (c - s) * (0.25 + 0.75 * t))


def plot(f: pd.DataFrame, summ: pd.DataFrame, floor: pd.DataFrame, cd: pd.DataFrame, common_from: int,
         late_from: int, title: str, out: Path) -> Path:
    """`summ`: the late window's summary. `cd`: per-chunk phase B differences (third row, if any)."""
    models = [m for m in MODELS if m in set(f.model)]
    rows = 3 if len(cd) else 2
    fig, axes = style.subplots(rows, len(models), figsize=(5.4 * len(models), 4.1 * rows), squeeze=False)
    for j, model in enumerate(models):
        d, s = f[f.model == model], summ[summ.model == model]
        sw = sorted(s[s.kind == "sink_window"].budget.dropna())
        ax = axes[0, j]
        style.panel_title(ax, f"{SHORT[model]} · LPIPS to reference per chunk, sink_window")
        for i, b in enumerate(sw):
            g = d[(d.kind == "sink_window") & (d.budget == b)]
            m = g.groupby(["chunk", "workload"]).lpips.mean().groupby("chunk").mean()
            ax.plot(m.index, m.values, color=_shade(MODEL_COLORS[model], (i + 1) / len(sw)), **LINE)
            ax.annotate(f"{b:g}", (m.index[-1], m.values[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=TEXT_2, va="center")
        for c in (common_from, late_from):
            ax.axvline(c, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlim(0, N_CHUNKS + 3)
        ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
        ax.set_ylabel("LPIPS to reference (scene mean)", fontsize=9, color=TEXT_2)

        ax = axes[1, j]
        style.panel_title(ax, f"{SHORT[model]} · mean over chunks {late_from}-60 vs past chunks kept")
        p = s[s.kind == "sink_window"].sort_values("budget")
        ax.fill_between(p.budget, p.q25, p.q75, color=_shade(MODEL_COLORS[model], 0.15), linewidth=0)
        ax.plot(p.budget, p.lpips_mean, color=MODEL_COLORS[model], marker="o", markersize=4, **LINE)
        ax.errorbar(p.budget, p.lpips_mean, yerr=[p.lpips_mean - p.ci_lo, p.ci_hi - p.lpips_mean],
                    color=MODEL_COLORS[model], linestyle="none", capsize=3, linewidth=1.2)
        for kind, marker, dx in (("view_overlap", "D", 1.06), ("random", "s", 1 / 1.06)):
            q = s[s.kind == kind]
            if len(q):    # nudged apart in x so the CIs don't overlap the sink_window point
                ax.errorbar(q.budget * dx, q.lpips_mean, yerr=[q.lpips_mean - q.ci_lo, q.ci_hi - q.lpips_mean],
                            color=TEXT, marker=marker, markersize=6, linestyle="none", capsize=3)
        if len(floor) and model in set(floor.model):
            ax.axhline(floor[floor.model == model].lpips_mean.iloc[0], color=TEXT_2, linewidth=1,
                       linestyle=(0, (1, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(sw)
        ax.set_xticklabels([f"{b:g}" for b in sw])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Past chunks kept (sink + window [+ k])", fontsize=9, color=TEXT_2)
        ax.set_ylabel("LPIPS to reference (mean, 95% CI, IQR band)", fontsize=9, color=TEXT_2)

        if rows == 3:
            ax = axes[2, j]
            style.panel_title(ax, f"{SHORT[model]} · minus sink_window at the same budget, per chunk")
            c = cd[cd.model == model]
            if c.empty:
                ax.text(0.5, 0.5, "no phase B runs", transform=ax.transAxes, ha="center", color=TEXT_2)
            budgets = sorted(c.budget.unique())
            for kind, dash in (("view_overlap", "-"), ("random", (0, (3, 2)))):
                for i, b in enumerate(budgets):
                    g = c[(c.kind == kind) & (c.budget == b)].sort_values("chunk")
                    if g.empty:
                        continue
                    col = _shade(MODEL_COLORS[model], (i + 1) / len(budgets))
                    ax.fill_between(g.chunk, g.ci_lo, g.ci_hi, color=col, alpha=0.18, linewidth=0)
                    ax.plot(g.chunk, g.diff_mean, color=col, linestyle=dash, linewidth=1.6)
                    ax.annotate(f"{b:g}", (g.chunk.iloc[-1], g.diff_mean.iloc[-1]), xytext=(4, 0),
                                textcoords="offset points", fontsize=8, color=TEXT_2, va="center")
            ax.axhline(0, color=TEXT_2, linewidth=1)
            ax.axvline(late_from, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
            ax.set_xlim(0, N_CHUNKS + 3)
            ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
            ax.set_ylabel("Δ LPIPS (negative = closer to reference)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, **LINE),
               plt.Line2D([], [], color=TEXT, marker="D", linestyle="none"),
               plt.Line2D([], [], color=TEXT, marker="s", linestyle="none"),
               plt.Line2D([], [], color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))]
    labels = ["sink_window (darker = more chunks kept)", "view_overlap (row 3: solid)",
              "random older chunks (row 3: dashed)", f"floor / chunks {common_from} and {late_from}"]
    return style.finish(fig, title, handles, labels, out, ncol=2)


def make(runs: Path, out: Path, baseline_runs: str | None = None, floor_runs: str = "runs/rq3_attention",
         common_from: int = 18, late_from: int = 45, onset_lpips: float = 0.02) -> list[Path]:
    runs = _abs(runs)
    load = lambda r: load_fidelity(r) if r.exists() else pd.DataFrame()
    new = load(runs)
    base = load(_abs(baseline_runs)) if baseline_runs and _abs(baseline_runs) != runs else pd.DataFrame()
    new, reg = split_repeats(new, base)
    f = pd.concat([base, new], ignore_index=True)
    if f.empty:
        return []
    f = f[(f.ref_seed == f.seed) & (f.ref_policy == f.model.map(REF_POLICY))]    # same-seed reference only
    f = prepare(f)
    if f.empty:
        return []
    summ, prs = [], []
    for first in (common_from, late_from):
        sm = scene_means(f, first)
        s = summary(f, sm, onset_lpips)
        s["equiv_budget"] = equivalent_budget(s)
        summ.append(s.assign(chunks=f"{first}-60"))
        prs.append(pairs(sm).assign(chunks=f"{first}-60"))
    lead = lambda d: d[["chunks", *[c for c in d.columns if c != "chunks"]]]
    summ, prs = lead(pd.concat(summ, ignore_index=True)), lead(pd.concat(prs, ignore_index=True))
    floor = floor_table(_abs(floor_runs))
    cd = chunk_diffs(f)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for df, name in ((summ, "fidelity_summary.csv"), (prs, "fidelity_pairs.csv"), (floor, "fidelity_floor.csv"),
                     (regression_table(reg), "fidelity_regression.csv")):
        if len(df):
            df.to_csv(out / name, index=False, float_format="%.4f")
            written.append(out / name)
    gpu = f.gpu.mode().iloc[0] if f.gpu.notna().any() else "?"
    written.append(plot(f, summ[summ.chunks == f"{late_from}-60"], floor, cd, common_from, late_from,
                        f"RQ3 phase B · fidelity to the full-history session ({gpu}, 20 loops)", out / "fidelity.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_retention"))
    ap.add_argument("--baseline-runs", default=None)
    ap.add_argument("--floor-runs", default="runs/rq3_attention")
    ap.add_argument("--late-from", type=int, default=45)
    args = ap.parse_args()
    for f in make(args.root, args.out, baseline_runs=args.baseline_runs, floor_runs=args.floor_runs,
                  late_from=args.late_from):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
