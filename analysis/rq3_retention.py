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

Summary per (model, policy): mean LPIPS over chunks `common_from`..60 per scene (the same chunks for every
budget; 18 = after the largest phase B budget, 17, starts evicting), then mean and bootstrap 95% CI over
scenes. Floor: the phase A capture replays (`floor_runs`, same latents) against their clean twins: 0 for
LingBot (bit-exact), Matrix-Game's VAE decode noise between processes.

  fidelity.png            LPIPS to the reference per chunk (one line per budget), and the chunk mean vs budget
  fidelity_summary.csv    per model x policy: budget, mean / CI / scene IQR, onset (first chunk > `onset_lpips`)
  fidelity_pairs.csv      paired differences between neighbouring `sink_window` budgets (and, once phase B
                          runs exist, each `view_overlap` / `random` vs `sink_window` at the same budget)
  fidelity_floor.csv      per model: LPIPS / PSNR of the capture replays vs their clean twins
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


def scene_means(f: pd.DataFrame, common_from: int) -> pd.DataFrame:
    g = f[f.chunk >= common_from]
    return g.groupby(["model", "kind", "policy", "budget", "workload"], dropna=False).lpips.mean().reset_index()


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


def plot(f: pd.DataFrame, summ: pd.DataFrame, floor: pd.DataFrame, common_from: int, title: str, out: Path) -> Path:
    models = [m for m in MODELS if m in set(f.model)]
    fig, axes = style.subplots(2, len(models), figsize=(5.4 * len(models), 8.2), squeeze=False)
    for j, model in enumerate(models):
        d, s = f[f.model == model], summ[summ.model == model]
        sw = sorted(s[s.kind == "sink_window"].budget.dropna())
        ax = axes[0, j]
        style.panel_title(ax, f"{SHORT[model]} · LPIPS to the reference session, per chunk (sink_window)")
        for i, b in enumerate(sw):
            g = d[(d.kind == "sink_window") & (d.budget == b)]
            m = g.groupby(["chunk", "workload"]).lpips.mean().groupby("chunk").mean()
            ax.plot(m.index, m.values, color=_shade(MODEL_COLORS[model], (i + 1) / len(sw)), **LINE)
            ax.annotate(f"{b:g}", (m.index[-1], m.values[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=TEXT_2, va="center")
        ax.axvline(common_from, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlim(0, N_CHUNKS + 3)
        ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
        ax.set_ylabel("LPIPS to reference (scene mean)", fontsize=9, color=TEXT_2)

        ax = axes[1, j]
        style.panel_title(ax, f"{SHORT[model]} · mean over chunks {common_from}-60 vs past chunks kept")
        p = s[s.kind == "sink_window"].sort_values("budget")
        ax.fill_between(p.budget, p.q25, p.q75, color=_shade(MODEL_COLORS[model], 0.15), linewidth=0)
        ax.plot(p.budget, p.lpips_mean, color=MODEL_COLORS[model], marker="o", markersize=4, **LINE)
        ax.errorbar(p.budget, p.lpips_mean, yerr=[p.lpips_mean - p.ci_lo, p.ci_hi - p.lpips_mean],
                    color=MODEL_COLORS[model], linestyle="none", capsize=3, linewidth=1.2)
        for kind, marker in (("view_overlap", "D"), ("random", "s")):
            q = s[s.kind == kind]
            if len(q):
                ax.errorbar(q.budget, q.lpips_mean, yerr=[q.lpips_mean - q.ci_lo, q.ci_hi - q.lpips_mean],
                            color=TEXT, marker=marker, markersize=6, linestyle="none", capsize=3)
        if len(floor) and model in set(floor.model):
            ax.axhline(floor[floor.model == model].lpips_mean.iloc[0], color=TEXT_2, linewidth=1,
                       linestyle=(0, (1, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(sw)
        ax.set_xticklabels([f"{b:g}" for b in sw])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Past chunks kept (sink + window)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("LPIPS to reference (mean, 95% CI, IQR band)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, **LINE),
               plt.Line2D([], [], color=TEXT, marker="D", linestyle="none"),
               plt.Line2D([], [], color=TEXT, marker="s", linestyle="none"),
               plt.Line2D([], [], color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))]
    labels = ["sink_window (darker = more chunks kept)", "view_overlap", "random older chunks",
              "floor (same latents, other process) / first common chunk"]
    return style.finish(fig, title, handles, labels, out, ncol=2)


def make(runs: Path, out: Path, baseline_runs: str | None = None, floor_runs: str = "runs/rq3_attention",
         common_from: int = 18, onset_lpips: float = 0.02) -> list[Path]:
    roots = [Path(runs)] + ([_abs(baseline_runs)] if baseline_runs and _abs(baseline_runs) != Path(runs) else [])
    f = pd.concat([load_fidelity(r) for r in roots if r.exists()], ignore_index=True)
    if f.empty:
        return []
    f = prepare(f[f.ref_seed == f.seed])
    if f.empty:
        return []
    sm = scene_means(f, common_from)
    summ = summary(f, sm, onset_lpips)
    floor = floor_table(_abs(floor_runs))
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for df, name in ((summ, "fidelity_summary.csv"), (pairs(sm), "fidelity_pairs.csv"), (floor, "fidelity_floor.csv")):
        if len(df):
            df.to_csv(out / name, index=False, float_format="%.4f")
            written.append(out / name)
    gpu = f.gpu.mode().iloc[0] if f.gpu.notna().any() else "?"
    written.append(plot(f, summ, floor, common_from, f"RQ3 phase B · fidelity to the full-history session ({gpu}, 20 loops)",
                        out / "fidelity.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_retention"))
    ap.add_argument("--baseline-runs", default=None)
    ap.add_argument("--floor-runs", default="runs/rq3_attention")
    args = ap.parse_args()
    for f in make(args.root, args.out, baseline_runs=args.baseline_runs, floor_runs=args.floor_runs):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
