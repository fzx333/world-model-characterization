"""RQ2 follow-up: HY-World context ablation (`configs/experiments/rq2_hy_ablation.yaml`).

    python analysis/hy_ablation.py runs/rq2_hy_ablation --out figures/rq2_hy_ablation
    python scripts/make_figures.py --only rq2_hy_ablation

Each chunk's context is chunk 0 (sink), the 3 most recent chunks, and one older chunk retrieved by
view overlap; the `ctx_sources` policy keeps any subset (2^3 variants, all on = native). Revisit
minus phase-matched same-gap control (`wmh/eval/revisit.py`) as in `rq2_pareto`, mean per scene
then across scenes.

  ablation_gap.png       revisit minus control vs gap; columns = long-range sources kept (none,
                         chunk 0, retrieved, both), rows = workload family; solid = recent chunks
                         kept, dashed = dropped. Native is "chunk 0 + retrieved", solid.
  ablation_dots.png      the same at gaps 2-4 and >= 16, one row per variant.
  ablation_summary.csv   one row per (family, variant): revisit minus control by gap range, revisit
                         LPIPS, frame change, systems medians (chunks >= warmup), pairs.
  ablation_effects.csv   2^3 main effects per (family, gap range): mean over the 4 variants with
                         the source minus the 4 without (negative = the source makes revisits
                         closer), and the retrieval effect split by `place_retrieved`: whether the
                         chunk retrieval picks for the revisit chunk (same in every variant, since
                         it depends only on the camera path; read from the all-on run) is an
                         earlier view of the revisit's place. If retrieval works by bringing back
                         the place, its effect is negative there and ~0 elsewhere.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import style
from load import load_frame_change, load_revisit, load_traces
from rq2_pareto import GAP_BINS, _bin_mean, _bin_x, _gap_axis, family, systems
from style import LINE, SERIES, TEXT, TEXT_2

SOURCES = ["sink", "recent", "retrieved"]
NAMES = {"sink": "chunk 0", "recent": "recent", "retrieved": "retrieved"}
RANGES = {"2-4": (2, 5), "5-15": (5, 16), ">=16": (16, 10**6)}
LONG_RANGE = [(0, 0), (1, 0), (0, 1), (1, 1)]     # (sink, retrieved): the four columns
RUN = ["model", "gpu", "workload", "policy"]


def variant(sink, recent, retrieved) -> str:
    on = [NAMES[s] for s, v in zip(SOURCES, (sink, recent, retrieved)) if v]
    label = " + ".join(on) if on else "none (text + image only)"
    return f"{label} (native)" if len(on) == 3 else label


def _flags(df: pd.DataFrame) -> pd.DataFrame:
    for s in SOURCES:
        df[s] = df[f"policy_{s}"].astype(int)
    df["variant"] = [variant(*v) for v in zip(*(df[s] for s in SOURCES))]
    return df


def _order(df: pd.DataFrame) -> list[str]:
    """Native first, then by number of sources, recent before chunk 0 before retrieved."""
    v = df.drop_duplicates("variant")
    key = {r.variant: (-(r.sink + r.recent + r.retrieved), -r.recent, -r.sink, -r.retrieved)
           for r in v.itertuples()}
    return sorted(key, key=key.get)


def place_retrieved(pairs: pd.DataFrame, traces: pd.DataFrame) -> pd.Series:
    """Per pair: is the chunk retrieval picks for the revisit chunk (from the all-on run of the
    same workload) an earlier view of the revisit's place? NaN where nothing is retrieved."""
    t = traces[(traces.sink == 1) & (traces.recent == 1) & (traces.retrieved == 1) & traces.ctx_chunks.notna()]
    picked = {}
    for (wl, c), ctx in zip(zip(t.workload, t.chunk_idx), t.ctx_chunks):
        r = [i for i in ctx if i != 0 and not c - 3 <= i < c]
        picked[(wl, c)] = r[0] if r else None
    firsts = pairs.groupby(["workload", "revisit"])["first"].agg(set)
    out = []
    for wl, rv in zip(pairs.workload, pairs.revisit):
        r = picked.get((wl, rv))
        out.append(np.nan if r is None else float(r in firsts[(wl, rv)]))
    return pd.Series(out, index=pairs.index)


def _scene_mean(p: pd.DataFrame, col: str) -> float:
    p = p[p[col].notna()]
    return p.groupby("workload")[col].mean().mean() if len(p) else np.nan


def summarize(pairs: pd.DataFrame, sysm: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, v), g in pairs.groupby(["family", "variant"]):
        r = {"family": fam, "variant": v, **{s: int(g[s].iloc[0]) for s in SOURCES},
             "workloads": g.workload.nunique(), "pairs": len(g), "pairs_controlled": int(g["diff"].notna().sum())}
        for name, (lo, hi) in RANGES.items():
            sel = g[(g.gap >= lo) & (g.gap < hi)]
            r[f"rmc_{name}"] = _scene_mean(sel, "diff")
            r[f"pairs_{name}"] = int(sel["diff"].notna().sum())
        r["revisit_minus_control"] = _scene_mean(g, "diff")
        r["lpips"] = _scene_mean(g, "lpips")
        f = fc[(fc.family == fam) & (fc.variant == v)] if not fc.empty else fc
        r["frame_change_lpips"] = _scene_mean(f, "frame_change_lpips") if len(f) else np.nan
        s = sysm[(sysm.family == fam) & (sysm.variant == v)]
        for c in ("s_per_chunk", "fps", "kv_gib", "peak_gib"):
            r[c] = s[c].median() if len(s) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_o"] = out.variant.map({v: i for i, v in enumerate(_order(pairs))})
    return out.sort_values(["family", "_o"]).drop(columns="_o")


def effects(pairs: pd.DataFrame) -> pd.DataFrame:
    """Main effect of each source: mean over variants with it minus mean over variants without,
    per scene and gap range, then across scenes. `retrieved | place` splits the retrieval effect
    by `place_retrieved`."""
    rows = []
    for fam, g in pairs.groupby("family"):
        for name, (lo, hi) in RANGES.items():
            sel = g[(g.gap >= lo) & (g.gap < hi) & g["diff"].notna()]
            cells = sel.groupby(["workload"] + SOURCES)["diff"].mean().reset_index()
            for s in SOURCES:
                per_scene = cells.groupby(["workload", s])["diff"].mean().unstack()
                eff = (per_scene.get(1) - per_scene.get(0)).mean() if {0, 1} <= set(per_scene.columns) else np.nan
                rows.append({"family": fam, "gaps": name, "source": s, "subset": "all pairs",
                             "effect": eff, "pairs": len(sel)})
            for flag, label in ((1.0, "place retrieved"), (0.0, "place not retrieved")):
                sub = sel[sel.place_retrieved == flag]
                c = sub.groupby(["workload", "retrieved"])["diff"].mean().unstack()
                eff = (c.get(1) - c.get(0)).mean() if {0, 1} <= set(c.columns) else np.nan
                rows.append({"family": fam, "gaps": name, "source": "retrieved", "subset": label,
                             "effect": eff, "pairs": len(sub)})
    return pd.DataFrame(rows)


def plot_gap(pairs: pd.DataFrame, title: str, out: Path) -> Path:
    fams = sorted(pairs.family.unique())
    fig, axes = style.subplots(len(fams), len(LONG_RANGE), figsize=(4.2 * len(LONG_RANGE), 3.6 * len(fams) + 0.6),
                               sharey="row", sharex="row", squeeze=False)
    for row, fam in zip(axes, fams):
        g = pairs[(pairs.family == fam) & pairs["diff"].notna()].copy()
        g["bin"] = pd.cut(g.gap, GAP_BINS, right=False)
        for ax, (sink, ret) in zip(row, LONG_RANGE):
            long = [NAMES[s] for s, v in (("sink", sink), ("retrieved", ret)) if v]
            style.panel_title(ax, f"{fam} · {' + '.join(long) if long else 'no long-range source'}")
            for recent, dashed in ((1, False), (0, True)):
                p = g[(g.sink == sink) & (g.retrieved == ret) & (g.recent == recent)]
                if p.empty:
                    continue
                d = _bin_mean(p, "diff")
                ax.plot(_bin_x(d.index), d.values, color=SERIES[0] if recent else SERIES[1],
                        **{**LINE, **({"linestyle": (0, (4, 3))} if dashed else {})})
            ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
            _gap_axis(ax, g.gap.max())
            ax.set_xlabel("Revisit gap (chunks)", fontsize=9, color=TEXT_2)
        row[0].set_ylabel("Revisit - control LPIPS (< 0: closer)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=SERIES[0], **LINE),
               plt.Line2D([], [], color=SERIES[1], **{**LINE, "linestyle": (0, (4, 3))})]
    labels = ["3 recent chunks kept", "recent chunks dropped"]
    return style.finish(fig, title, handles, labels, out)


def plot_dots(summary: pd.DataFrame, title: str, out: Path) -> Path:
    fams = sorted(summary.family.unique())
    fig, axes = style.subplots(1, len(fams), figsize=(5.6 * len(fams), 4.4), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        s = summary[summary.family == fam].reset_index(drop=True)
        y = np.arange(len(s))[::-1]
        for col, color, marker in (("rmc_2-4", SERIES[1], "o"), ("rmc_>=16", SERIES[0], "D")):
            ax.plot(s[col], y, marker, color=color, markersize=8, markeredgecolor=style.SURFACE, markeredgewidth=1.5)
        ax.axvline(0, color=TEXT_2, linewidth=1, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(y)
        ax.set_yticklabels(s.variant, fontsize=9, color=TEXT)
        style.panel_title(ax, f"{fam} · {int(s.workloads.max())} scenes")
        ax.set_xlabel("Revisit - control LPIPS (< 0: closer)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], marker=m, color=c, linestyle="none", markersize=8)
               for m, c in (("D", SERIES[0]), ("o", SERIES[1]))]
    return style.finish(fig, title, handles, ["gaps >= 16", "gaps 2-4"], out)


def make(runs: Path, out: Path, warmup: int = 2) -> list[Path]:
    pairs, traces = load_revisit(runs), load_traces(runs)
    if pairs.empty or traces.empty:
        return []
    pairs = _flags(pairs[pairs["mode"] == "clean"].copy())
    traces = _flags(traces[traces["mode"] == "clean"].copy())
    pairs["family"] = pairs.workload.map(family)
    pairs["diff"] = pairs.lpips - pairs.lpips_control
    pairs["place_retrieved"] = place_retrieved(pairs, traces)
    sysm = systems(traces, warmup).merge(traces.drop_duplicates(RUN)[RUN + ["variant"]], on=RUN)
    sysm["family"] = sysm.workload.map(family)
    fc = load_frame_change(runs)
    if not fc.empty:
        fc = _flags(fc[fc["mode"] == "clean"].copy())
        fc["family"] = fc.workload.map(family)

    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(pairs, sysm, fc)
    written = [out / "ablation_summary.csv", out / "ablation_effects.csv"]
    summary.to_csv(written[0], index=False, float_format="%.4f")
    effects(pairs).to_csv(written[1], index=False, float_format="%.4f")
    gpu = pairs.gpu.mode().iloc[0]
    written.append(plot_gap(pairs, f"HY-World context ablation on {gpu} · revisit minus same-gap control (clean)",
                            out / "ablation_gap.png"))
    written.append(plot_dots(summary, f"HY-World context ablation on {gpu} · revisit minus control by variant",
                             out / "ablation_dots.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq2_hy_ablation"))
    ap.add_argument("--warmup", type=int, default=2, help="chunks left out of systems medians")
    args = ap.parse_args()
    for f in make(args.root, args.out, warmup=args.warmup):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
