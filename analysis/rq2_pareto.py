"""RQ2: cache budget vs revisit consistency — systems/quality Pareto frontier.

    python analysis/rq2_pareto.py runs/rq2_sweep --out figures/rq2
    python scripts/make_figures.py --only rq2           # via configs/figures.yaml

Per (model, GPU), from clean runs with revisit LPIPS in eval.json:
  <tag>_gap.png     mean revisit LPIPS vs revisit gap (chunks between first view and revisit),
                    one line per policy, one panel per workload family (rq2_loop, rq2_oab).
                    A dot on each sink_window line marks gap = window, the last gap at which
                    the first view is still cached. Dotted: the same-gap control (LPIPS of
                    non-revisit pairs from the same run at the same gap, nearest the revisit
                    in time and not at the same place, wmh/eval/revisit.py);
                    second row: revisit minus control over pairs that have one (below 0 =
                    revisits are closer than any two frames that far apart).
  <tag>_pareto.png  mean revisit LPIPS against peak memory and against throughput, one point
                    per policy, Pareto-optimal policies joined. LPIPS here is averaged over the
                    pairs every policy has (`full` OOMs, so only its early pairs exist), first
                    per workload, then across workloads, so each scene counts once.
  <tag>_camera.png  (runs with eval.json["camera"], i.e. rotation-only workloads) how far the
                    generated camera is from the command over the session; the fraction of
                    nominal revisit pairs whose views actually line up (within ALIGNED_DEG);
                    and LPIPS vs gap on those aligned pairs only, where LPIPS measures whether
                    the place was redrawn the same, not where the camera ended up.
  models_gap.png    (more than one model) revisit minus control vs gap for each model's own
                    design and the budgeted models' smallest/largest full-session budgets; second
                    row (runs that record their context, i.e. HY-World retrieval): pairs split by
                    whether any earlier view of the revisit's place, other than the always-kept
                    chunk 0, was in the revisit chunk's context (`place_in_ctx`).
  summary.csv       one row per (model, GPU, family, policy): systems medians and LPIPS
                    (matched pairs, all pairs, first view cached vs evicted, aligned pairs),
                    revisit minus same-gap control (`revisit_minus_control`, over all of the
                    run's pairs that have a control, not just matched pairs; each control sits
                    within a few chunks of its revisit, so it is phase-matched either way; split
                    by whether the first view was in context, `rmc_first_cached` / `_evicted`,
                    pooled over pairs). "In context": within the sink_window, or, for adapters
                    that pick context in step() (HY-World retrieval), in the revisit chunk's
                    recorded `ctx_chunks`; `full`/`native` count as cached otherwise,
                    frame change between consecutive chunk-end frames (`frame_change_lpips`,
                    `frame_change_mae` in 0-255 pixel units, over chunks every policy reached,
                    like lpips_matched), plus camera error and aligned fraction where the camera
                    was scored.

Systems numbers are medians over chunks >= `warmup` (chunk 0 is short, chunk 1 compiles).
LingBot doesn't follow commanded camera motion, so nominal-pose LPIPS mixes camera error with
memory (docs/design.md): prefer the aligned-pair numbers where they exist.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_camera, load_frame_change, load_revisit, load_traces
from style import GIB, LINE, OOM_MARKER, SERIES, TEXT, TEXT_2

RUN_KEYS = ["model", "gpu", "workload", "policy"]
# Ordinal blue ramp (dataviz sequential blue, steps 250..650) for sink_window budgets, small
# to large; `full` is the unbounded end in neutral ink and `native` takes categorical slot 2.
WINDOW_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
GAP_BINS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
ALIGNED_DEG = 5.0      # a revisit pair whose two views are within this angle counts as aligned
MIN_BIN_PAIRS = 5      # gap bins with fewer aligned pairs are left out of the aligned-LPIPS line
CONTROL_LINE = {"linewidth": 1.2, "linestyle": (0, (1, 2)), "dash_capstyle": "round"}


def _bin_x(bins) -> list[float]:
    """Geometric centre of each [left, right) gap bin, for a log-2 x axis."""
    return [np.sqrt(b.left * (b.right - 1)) if b.right - 1 > b.left else b.left for b in bins]


def _gap_axis(ax, max_gap) -> None:
    ax.set_xscale("log", base=2)
    ticks = [t for t in (2, 4, 8, 16, 32, 64, 128, 256) if t <= max_gap + 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(2, max_gap + 1)
    ax.set_xlabel("Revisit gap (chunks; chunk length differs by model)", fontsize=9, color=TEXT_2)


def family(workload: str) -> str:
    """`rq2_loop_12` -> `rq2_loop`: workloads built from different cases the same way."""
    head, _, tail = workload.rpartition("_")
    return head if tail.isdigit() else workload


def systems(traces: pd.DataFrame, warmup: int) -> pd.DataFrame:
    """One row per run: median chunk time, fps, KV and peak memory; OOM chunk if any."""
    df = traces.sort_values(RUN_KEYS + ["chunk_idx"])
    df["frames_per_chunk"] = df.groupby(RUN_KEYS).frames_total.diff().fillna(df.frames_total)
    df["fps"] = df.frames_per_chunk / (df.t_chunk_ms / 1000)
    steady = df[df.chunk_idx >= warmup]
    agg = steady.groupby(RUN_KEYS).agg(
        s_per_chunk=("t_chunk_ms", lambda x: x.median() / 1000), fps=("fps", "median"),
        kv_gib=("kv_bytes", lambda x: x.median() / GIB),
        peak_gib=("mem_peak_bytes", lambda x: x.median() / GIB))
    agg["oom_chunk"] = df.groupby(RUN_KEYS).oom_chunk.first()
    return agg.reset_index()


def _policy_order(pol: pd.DataFrame) -> list[str]:
    """sink_window by window, then full, then native; anything else after."""
    win = pol.set_index("policy").policy_window
    rank = {"sink_window": 0, "full": 1, "native": 2}
    return sorted(pol.policy, key=lambda p: (rank.get(p.split("-")[0], 3), win.get(p, 0) or 0, p))


def _colors(pol: pd.DataFrame) -> dict[str, str]:
    windows = pol[pol.policy_name == "sink_window"].sort_values("policy_window").policy.tolist()
    ramp = WINDOW_RAMP if len(windows) == len(WINDOW_RAMP) else \
        [WINDOW_RAMP[int(i)] for i in np.linspace(0, len(WINDOW_RAMP) - 1, len(windows))]
    colors = dict(zip(windows, ramp))
    extra = iter(SERIES[1:])
    for p in pol.policy:
        if p not in colors:
            colors[p] = TEXT if p.startswith("full") else next(extra, TEXT_2)
    return colors


def _label(policy: str, window) -> str:
    return f"window {int(window)}" if pd.notna(window) else policy


def matched(pairs: pd.DataFrame) -> pd.DataFrame:
    """Pairs scored for every policy of the same model/GPU/workload."""
    key = ["first", "revisit"]
    n_pol = pairs.groupby(["model", "gpu", "workload"]).policy.transform("nunique")
    n_have = pairs.groupby(["model", "gpu", "workload"] + key).policy.transform("nunique")
    return pairs[n_have == n_pol]


def _scene_mean(pairs: pd.DataFrame, col: str = "lpips") -> pd.Series:
    """Mean per workload, then across workloads, per policy."""
    return pairs.groupby(["policy", "workload"])[col].mean().groupby("policy").mean()


def _matched_chunks(fc: pd.DataFrame) -> pd.DataFrame:
    """Frame-change rows for chunks every policy of the workload reached (OOM runs stop early)."""
    run = ["model", "gpu", "workload"]
    last = fc.groupby(run + ["policy"], dropna=False).chunk_idx.max().groupby(run, dropna=False).min()
    return fc[fc.chunk_idx.values <= fc.join(last.rename("last"), on=run)["last"].values]


def summarize(pairs: pd.DataFrame, runs: pd.DataFrame, fc: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    fc = fc if fc is not None and not fc.empty else None
    for (model, gpu, fam), g in pairs.groupby(["model", "gpu", "family"], dropna=False):
        r = runs[(runs.model == model) & (runs.gpu == gpu) & (runs.family == fam)]
        sysm = r.groupby("policy")[["s_per_chunk", "fps", "kv_gib", "peak_gib"]].median()
        oom = r.groupby("policy").oom_chunk.min()
        m = matched(g)
        lp_matched, lp_all = _scene_mean(m), _scene_mean(g)
        cached = g[g.first_cached].groupby("policy").lpips.mean()
        evicted = g[~g.first_cached].groupby("policy").lpips.mean()
        full = lp_matched.get(next((p for p in lp_matched.index if p.startswith("full")), None), np.nan)
        # All pairs with a control, not only matched ones (more pairs). Controls are drawn within a
        # few chunks of their revisit (phase-matched), so this doesn't mix session phases. Before
        # 2026-11-05 they came from anywhere in the run, which made matched pairs misleading.
        ctl = g[g.lpips_control.notna()].assign(diff=lambda d: d.lpips - d.lpips_control)
        lp_ctl, lp_ctl_rev, lp_diff = (_scene_mean(ctl, c) for c in ("lpips_control", "lpips", "diff"))
        diff_cached, diff_evicted = (ctl[ctl.first_cached == c].groupby("policy")["diff"].mean() for c in (True, False))
        f = None
        if fc is not None:
            f = fc[(fc.model == model) & (fc.gpu == gpu) & (fc.family == fam)]
            f = _matched_chunks(f) if len(f) else None
        for policy in _policy_order(g.drop_duplicates("policy")):
            rows.append({
                "model": model, "gpu": gpu, "family": fam, "policy": policy,
                "workloads": g[g.policy == policy].workload.nunique(),
                "pairs": int((g.policy == policy).sum()), "pairs_matched": int((m.policy == policy).sum()),
                **(sysm.loc[policy].to_dict() if policy in sysm.index else {}),
                "oom_chunk": oom.get(policy),
                "lpips_matched": lp_matched.get(policy), "lpips_matched_minus_full": lp_matched.get(policy) - full,
                "lpips_all": lp_all.get(policy),
                "lpips_first_cached": cached.get(policy), "lpips_first_evicted": evicted.get(policy),
                "pairs_controlled": int((ctl.policy == policy).sum()),
                "lpips_controlled": lp_ctl_rev.get(policy), "lpips_control": lp_ctl.get(policy),
                "revisit_minus_control": lp_diff.get(policy),
                "pairs_first_cached": int(((g.policy == policy) & g.first_cached).sum()),
                "rmc_first_cached": diff_cached.get(policy), "rmc_first_evicted": diff_evicted.get(policy),
                "frame_change_lpips": _scene_mean(f, "frame_change_lpips").get(policy) if f is not None else np.nan,
                "frame_change_mae": _scene_mean(f, "frame_change_mae").get(policy) if f is not None else np.nan,
            })
    return pd.DataFrame(rows)


def _bin_mean(p: pd.DataFrame, col: str) -> pd.Series:
    """Mean per (workload, gap bin), then across workloads, so long scenes don't dominate."""
    p = p[p[col].notna()]
    return p.groupby(["bin", "workload"], observed=True)[col].mean().groupby("bin", observed=True).mean()


def plot_gap(pairs: pd.DataFrame, pol: pd.DataFrame, title: str, out: Path) -> Path:
    fams = sorted(pairs.family.unique())
    has_ctl = pairs.lpips_control.notna().any()
    nrows = 2 if has_ctl else 1
    fig, axes = style.subplots(nrows, len(fams), figsize=(5.2 * len(fams), 4.6 + 3.2 * (nrows - 1)),
                               sharey="row", sharex="col", squeeze=False,
                               gridspec_kw={"height_ratios": [4, 2.6][:nrows]})
    colors, order = _colors(pol), _policy_order(pol)
    win = pol.set_index("policy").policy_window
    for col, fam in enumerate(fams):
        ax = axes[0, col]
        g = pairs[pairs.family == fam].copy()
        g["bin"] = pd.cut(g.gap, GAP_BINS, right=False)
        g["diff"] = g.lpips - g.lpips_control
        style.panel_title(ax, f"{fam} · {g.workload.nunique()} scenes")
        for policy in order:
            p = g[g.policy == policy]
            if p.empty:
                continue
            m = _bin_mean(p, "lpips")
            x = _bin_x(m.index)
            dashed = {"linestyle": (0, (4, 3))} if policy.startswith("full") else {}
            ax.plot(x, m.values, color=colors[policy], label=_label(policy, win.get(policy)),
                    **{**LINE, **dashed})
            if policy.startswith("full") and p.oom_chunk.notna().any():
                ax.plot(x[-1], m.values[-1], color=colors[policy], **OOM_MARKER)
            w = win.get(policy)
            if pd.notna(w) and len(x) > 1 and x[0] <= w <= x[-1]:
                ax.plot(w, np.interp(w, x, m.values), "o", color=colors[policy], markersize=8,
                        markeredgecolor=style.SURFACE, markeredgewidth=2)
            if has_ctl:
                c, d = _bin_mean(p, "lpips_control"), _bin_mean(p, "diff")
                ax.plot(_bin_x(c.index), c.values, color=colors[policy], **CONTROL_LINE)
                axes[1, col].plot(_bin_x(d.index), d.values, color=colors[policy],
                                  **{**LINE, **({"linestyle": (0, (4, 3))} if policy.startswith("full") else {})})
        for a in axes[:, col]:
            _gap_axis(a, g.gap.max())
        if has_ctl:
            axes[0, col].set_xlabel("")
            axes[1, col].axhline(0, color=TEXT_2, linewidth=1, zorder=1)
            n_c = int(g[g.lpips_control.notna()].drop_duplicates(["workload", "first", "revisit"]).shape[0])
            n_all = int(g.drop_duplicates(["workload", "first", "revisit"]).shape[0])
            style.panel_title(axes[1, col], f"Revisit minus same-gap control · {n_c} of {n_all} pairs have one")
    axes[0, 0].set_ylabel("Revisit LPIPS (lower = more consistent)", fontsize=9, color=TEXT_2)
    axes[0, 0].set_ylim(bottom=0)
    if has_ctl:
        axes[1, 0].set_ylabel("LPIPS difference (< 0: revisit closer)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], marker="o", color=TEXT_2, linestyle="none", markersize=7),
                plt.Line2D([], [], marker="X", color=TEXT_2, linestyle="none", markersize=8)]
    labels += ["gap = window", "OOM: no later pairs"]
    if has_ctl:
        handles.append(plt.Line2D([], [], color=TEXT_2, **CONTROL_LINE))
        labels.append("same-gap control (nearby non-revisit pairs)")
    return style.finish(fig, title, handles, labels, out, ncol=5)


def _front(xs, ys, x_lower_better: bool) -> list[int]:
    """Indices of Pareto-optimal points (lower y better), sorted by x."""
    idx = sorted(range(len(xs)), key=lambda i: (xs[i] if x_lower_better else -xs[i], ys[i]))
    front, best = [], np.inf
    for i in idx:
        if ys[i] < best:
            front.append(i)
            best = ys[i]
    return front


def plot_pareto(summary: pd.DataFrame, pol: pd.DataFrame, title: str, out: Path) -> Path:
    fams = sorted(summary.family.unique())
    fig, axes = style.subplots(len(fams), 2, figsize=(10, 3.9 * len(fams) + 0.6), squeeze=False)
    colors = _colors(pol)
    win = pol.set_index("policy").policy_window
    axes_spec = [("peak_gib", "Peak GPU memory (GiB, median chunk)", True),
                 ("fps", "Throughput (frames/s, median chunk)", False)]
    for row, fam in zip(axes, fams):
        s = summary[(summary.family == fam) & summary.lpips_matched.notna()].reset_index(drop=True)
        n_pairs = int(s.pairs_matched.max()) if len(s) else 0
        spread = s.lpips_matched.max() - s.lpips_matched.min()
        for ax, (col, xlabel, lower) in zip(row, axes_spec):
            style.panel_title(ax, f"{fam} · {n_pairs} pairs every policy reached")
            front = _front(s[col].tolist(), s.lpips_matched.tolist(), lower)
            ax.plot(s[col][front], s.lpips_matched[front], color=TEXT_2, linewidth=1, zorder=1)
            ax.annotate(f"spread across policies: {spread:.3f}", (0.02, 0.04), xycoords="axes fraction",
                        fontsize=8, color=TEXT_2)
            for _, r in s.iterrows():
                oom = pd.notna(r.oom_chunk)
                ax.plot(r[col], r.lpips_matched, "X" if oom else "o", color=colors[r.policy],
                        markersize=10 if oom else 9, markeredgecolor=style.SURFACE, markeredgewidth=2,
                        label=_label(r.policy, win.get(r.policy)), zorder=2)
            ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
            ax.set_xlim(left=0)
            # From 0, so differences between policies read at the scale of LPIPS itself.
            ax.set_ylim(0, 1.15 * s.lpips_matched.max())
        row[0].set_ylabel("Revisit LPIPS (lower = more consistent)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    handles, labels = list(keep.values()), list(keep.keys())
    handles.append(plt.Line2D([], [], color=TEXT_2, linewidth=1))
    labels.append("Pareto front")
    if summary.oom_chunk.notna().any():
        handles.append(plt.Line2D([], [], marker="X", color=TEXT_2, linestyle="none", markersize=8))
        labels.append("OOMs (systems = until OOM)")
    return style.finish(fig, title, handles, labels, out, ncol=5)


# Lines on models_gap.png: (model, policy, label, dashed). Each model's own design plus, for the
# budgeted models, their smallest and largest budgets that run the whole session.
MODEL_LINES = [("hyworld", "native", "HY-World (retrieval)", False),
               ("lingbot", "sink_window-sink1-window32", "LingBot window 32", False),
               ("lingbot", "sink_window-sink1-window2", "LingBot window 2", True),
               ("matrixgame", "full", "Matrix-Game full", False),
               ("matrixgame", "native", "Matrix-Game native", True)]
MODEL_COLORS = {"hyworld": SERIES[2], "lingbot": SERIES[0], "matrixgame": SERIES[1]}


def plot_models(pairs: pd.DataFrame, out: Path) -> Path:
    """Revisit minus phase-matched control vs gap, models side by side (one GPU: the most common)."""
    gpu = pairs.gpu.mode().iloc[0]
    p = pairs[(pairs.gpu == gpu) & pairs.lpips_control.notna()].assign(diff=lambda d: d.lpips - d.lpips_control)
    fams = sorted(p.family.unique())
    has_place = "place_in_ctx" in p and p.place_in_ctx.notna().any()
    nrows = 2 if has_place else 1
    fig, axes = style.subplots(nrows, len(fams), figsize=(5.2 * len(fams), 3.8 * nrows + 0.6),
                               sharey="row", sharex="col", squeeze=False)
    handles, labels = [], []
    for col, fam in enumerate(fams):
        g = p[p.family == fam].copy()
        g["bin"] = pd.cut(g.gap, GAP_BINS, right=False)
        ax = axes[0, col]
        style.panel_title(ax, f"{fam} · revisit minus same-gap control")
        for model, policy, label, dashed in MODEL_LINES:
            m = g[(g.model == model) & (g.policy == policy)]
            if m.empty:
                continue
            d = _bin_mean(m, "diff")
            h, = ax.plot(_bin_x(d.index), d.values, color=MODEL_COLORS[model], label=label,
                         **{**LINE, **({"linestyle": (0, (4, 3))} if dashed else {})})
            if label not in labels:
                handles.append(h)
                labels.append(label)
        if has_place:
            ax2 = axes[1, col]
            h_ = g[g.place_in_ctx.notna()]
            for flag, dashed in ((True, False), (False, True)):
                m = h_[h_.place_in_ctx.astype(bool) == flag]
                if m.empty:
                    continue
                d = _bin_mean(m, "diff")
                ax2.plot(_bin_x(d.index), d.values, color=MODEL_COLORS.get(m.model.iloc[0], TEXT),
                         **{**LINE, **({"linestyle": (0, (4, 3))} if dashed else {})})
            n_in = int(h_.place_in_ctx.astype(bool).sum())
            style.panel_title(ax2, f"{fam} · HY-World by retrieval · {n_in} / {len(h_) - n_in} pairs")
        for a in axes[:, col]:
            _gap_axis(a, g.gap.max())
            a.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
        if has_place:
            axes[0, col].set_xlabel("")
    for a in axes[:, 0]:
        a.set_ylabel("LPIPS difference (< 0: revisit closer)", fontsize=9, color=TEXT_2)
    if has_place:
        c = MODEL_COLORS["hyworld"]
        handles += [plt.Line2D([], [], color=c, **LINE),
                    plt.Line2D([], [], color=c, **{**LINE, "linestyle": (0, (4, 3))})]
        labels += ["HY-World, an earlier view of the place in context", "HY-World, none in context (chunk 0 aside)"]
    return style.finish(fig, f"RQ2 · revisit advantage by model on {gpu} (clean, phase-matched control)",
                        handles, labels, out, ncol=4)


def camera_summary(pairs: pd.DataFrame, cam: pd.DataFrame) -> pd.DataFrame:
    """Per (model, GPU, family, policy): camera error and aligned-pair LPIPS, camera-scored runs only."""
    keys = ["model", "gpu", "family", "policy"]
    scored = pairs[pairs.offset_deg.notna()]
    if scored.empty or cam.empty:
        return pd.DataFrame(columns=keys)
    aligned = scored[scored.offset_deg < ALIGNED_DEG]
    out = pd.DataFrame({
        "camera_err_median_deg": cam.groupby(keys).err_deg.median(),
        "camera_err_last_deg": cam.sort_values("chunk_idx").groupby(keys + ["workload"]).err_deg.last()
                                  .groupby(keys).median(),
        "pairs_camera_scored": scored.groupby(keys).size(),
        "aligned_frac": scored.assign(a=scored.offset_deg < ALIGNED_DEG).groupby(keys).a.mean(),
        "pairs_aligned": aligned.groupby(keys).size(),
        "lpips_aligned": aligned.groupby(keys).lpips.mean(),
    })
    out["pairs_aligned"] = out.pairs_aligned.fillna(0).astype(int)
    return out.reset_index()


def plot_camera(cam: pd.DataFrame, pairs: pd.DataFrame, pol: pd.DataFrame, title: str, out: Path) -> Path:
    fig, axes = style.subplots(1, 3, figsize=(15, 4.6))
    colors, order = _colors(pol), _policy_order(pol)
    win = pol.set_index("policy").policy_window
    scored = pairs[pairs.offset_deg.notna()].copy()
    scored["bin"] = pd.cut(scored.gap, GAP_BINS, right=False)
    scored["aligned"] = scored.offset_deg < ALIGNED_DEG
    ax_err, ax_frac, ax_lp = axes
    style.panel_title(ax_err, f"Camera error vs command (deg, median of {cam.workload.nunique()} scenes)")
    style.panel_title(ax_frac, f"Revisit pairs actually aligned (< {ALIGNED_DEG:g} deg)")
    style.panel_title(ax_lp, "Revisit LPIPS, aligned pairs only")
    for policy in order:
        kw = {"color": colors[policy], "label": _label(policy, win.get(policy)),
              **LINE, **({"linestyle": (0, (4, 3))} if policy.startswith("full") else {})}
        c = cam[cam.policy == policy]
        if not c.empty:
            m = c.groupby("chunk_idx").err_deg.median()
            ax_err.plot(m.index, m.values, **kw)
        p = scored[scored.policy == policy]
        if p.empty:
            continue
        frac = p.groupby("bin", observed=True).aligned.mean()
        ax_frac.plot(_bin_x(frac.index), 100 * frac.values, **kw)
        a = p[p.aligned].groupby("bin", observed=True).lpips.agg(["mean", "size"])
        a = a[a["size"] >= MIN_BIN_PAIRS]
        if len(a):
            ax_lp.plot(_bin_x(a.index), a["mean"].values, marker="o", markersize=5, **kw)
    ax_err.set_xlabel("Chunk index (0.75 s each)", fontsize=9, color=TEXT_2)
    ax_err.set_ylim(bottom=0)
    ax_frac.set_ylim(0, 100)
    ax_lp.set_ylim(0, max(0.7, ax_lp.get_ylim()[1]))
    for ax in (ax_frac, ax_lp):
        _gap_axis(ax, scored.gap.max())
    ax_lp.annotate(f"bins with >= {MIN_BIN_PAIRS} aligned pairs", (0.02, 0.04), xycoords="axes fraction",
                   fontsize=8, color=TEXT_2)
    handles, labels = ax_err.get_legend_handles_labels()
    return style.finish(fig, title, handles, labels, out)


def make(runs: Path, out: Path, warmup: int = 2) -> list[Path]:
    """Figures + summary.csv for every finished, scored run under `runs`. Returns the files written."""
    pairs = load_revisit(runs)
    traces = load_traces(runs)
    if pairs.empty or traces.empty:
        return []
    pairs = pairs[pairs["mode"] == "clean"].copy()
    traces = traces[traces["mode"] == "clean"]
    pairs["family"] = pairs.workload.map(family)
    sink = pairs.get("policy_sink", pd.Series(np.nan, index=pairs.index))
    window = pairs.get("policy_window", pd.Series(np.nan, index=pairs.index))
    # sink_window keeps the `sink` oldest chunks and the `window` latest before the one being made.
    pairs["first_cached"] = ~(pairs.policy_name == "sink_window") | (pairs.gap <= window) | (pairs["first"] < sink)
    # Retrieval (HY-World) records which chunks each chunk attended to: cached = retrieved or recent.
    if "ctx_chunks" in traces:
        t = traces[traces.ctx_chunks.notna()]
        ctx = {k: set(v) for k, v in zip(zip(*(t[c] for c in RUN_KEYS + ["chunk_idx"])), t.ctx_chunks)}
        keys = list(zip(*(pairs[c] for c in RUN_KEYS + ["revisit"])))
        known = np.array([k in ctx for k in keys], dtype=bool)
        hit = np.array([f in ctx.get(k, ()) for f, k in zip(pairs["first"], keys)], dtype=bool)
        pairs.loc[known, "first_cached"] = hit[known]
        # Was any earlier view of the revisit's place (any first of a pair with this revisit) other
        # than chunk 0, which retrieval always keeps, in its context? NaN where context isn't recorded.
        firsts = pairs.groupby(RUN_KEYS + ["revisit"])["first"].agg(set)
        place = {k: bool((fs - {0}) & ctx[k]) for k, fs in firsts.items() if k in ctx}
        pairs["place_in_ctx"] = [place.get(k, np.nan) for k in keys]
    pairs["oom_chunk"] = pairs.oom_chunk.astype(float)
    for c in ("lpips_control", "n_control"):     # eval.json from before the control existed
        if c not in pairs:
            pairs[c] = np.nan
    sysm = systems(traces, warmup)
    sysm["family"] = sysm.workload.map(family)

    cam = load_camera(runs)
    if not cam.empty:
        cam = cam[cam["mode"] == "clean"].copy()
        cam["family"] = cam.workload.map(family)

    fc = load_frame_change(runs)
    if not fc.empty:
        fc = fc[fc["mode"] == "clean"].copy()
        fc["family"] = fc.workload.map(family)

    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(pairs, sysm, fc).merge(camera_summary(pairs, cam), how="left",
                                           on=["model", "gpu", "family", "policy"])
    written = [out / "summary.csv"]
    summary.to_csv(written[0], index=False, float_format="%.4f")
    pol_cols = ["policy", "policy_name"] + [c for c in ("policy_window",) if c in pairs]
    for (model, gpu), g in pairs.groupby(["model", "gpu"], dropna=False):
        pol = g.drop_duplicates("policy")[pol_cols].reindex(columns=["policy", "policy_name", "policy_window"])
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        written.append(plot_gap(g, pol, f"RQ2 · {model} on {gpu} · revisit LPIPS vs gap (clean)",
                                out / f"{tag}_gap.png"))
        s = summary[(summary.model == model) & (summary.gpu == gpu)]
        written.append(plot_pareto(s, pol, f"RQ2 · {model} on {gpu} · consistency vs cost (clean)",
                                   out / f"{tag}_pareto.png"))
        c = cam[(cam.model == model) & (cam.gpu == gpu)] if not cam.empty else cam
        if not c.empty:
            written.append(plot_camera(c, g, pol, f"RQ2 · {model} on {gpu} · camera following and "
                                       f"aligned revisits (rotation-only loops, clean)", out / f"{tag}_camera.png"))
    if pairs.model.nunique() > 1:
        written.append(plot_models(pairs, out / "models_gap.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq2"))
    ap.add_argument("--warmup", type=int, default=2, help="chunks left out of systems medians")
    args = ap.parse_args()
    for f in make(args.root, args.out, warmup=args.warmup):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
