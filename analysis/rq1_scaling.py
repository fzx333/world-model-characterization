"""RQ1: KV bytes, peak memory, attention share, chunk latency and FPS vs interaction length.

    python analysis/rq1_scaling.py runs/rq1_scaling --out figures/rq1
    python scripts/make_figures.py                      # via configs/figures.yaml

One figure per (model, GPU): KV cache, peak memory (with the GPU's capacity), chunk
latency and FPS against chunk index, one line per policy, OOM chunks marked.
Writes summary.csv next to the figures (the table view of the same numbers).
Latency/FPS come from `clean` runs only; attention share needs `instrumented` runs,
which get their own figure per (model, GPU): chunk time split into attention kernel,
KV-buffer growth (`kv_alloc`) and everything else, plus attention's share of it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_traces
from style import GIB, LINE, OOM_MARKER, SERIES, TEXT_2

# Chunks just before an OOM run against the allocator limit; leave them out of fitted slopes.
NEAR_OOM = 5
RUN_KEYS = ["model", "gpu", "policy", "mode"]


def _slope(x, y) -> float:
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run: how far it got and how cost grows per chunk."""
    rows = []
    for (model, gpu, policy, mode), g in df.groupby(RUN_KEYS, dropna=False):
        g = g.sort_values("chunk_idx")
        oom = g["oom_chunk"].dropna()
        fit = g[g.chunk_idx < oom.iloc[0] - NEAR_OOM] if len(oom) else g
        attn = _attn_columns(g, fit) if "t_attn_ms" in g and g.t_attn_ms.notna().any() else {}
        rows.append({
            "model": model, "gpu": gpu, "policy": policy, "mode": mode,
            "chunks_completed": int(g.chunk_idx.max()) + 1,
            "oom_chunk": int(oom.iloc[0]) if len(oom) else None,
            "kv_gib_last": g.kv_bytes.iloc[-1] / GIB,
            "peak_gib_last": g.mem_peak_bytes.iloc[-1] / GIB,
            "kv_gib_per_chunk": _slope(fit.chunk_idx, fit.kv_bytes / GIB),
            "latency_ms_per_chunk": _slope(fit.chunk_idx, fit.t_chunk_ms),
            "latency_s_first": g.t_chunk_ms.iloc[0] / 1000,
            "latency_s_last": g.t_chunk_ms.iloc[-1] / 1000,
            "non_kv_peak_gib": float(((g.mem_peak_bytes - g.kv_bytes) / GIB).median()),
            **attn,
        })
    return pd.DataFrame(rows)


def _attn_columns(g: pd.DataFrame, fit: pd.DataFrame) -> dict:
    share = g.t_attn_ms / g.t_chunk_ms
    over_half = g.chunk_idx[share >= 0.5]
    cols = {
        "attn_ms_per_chunk": _slope(fit.chunk_idx, fit.t_attn_ms),
        "attn_share_first": share.iloc[0],
        "attn_share_peak": share.max(),
        "attn_share_peak_chunk": int(g.chunk_idx[share.idxmax()]),
        "attn_over_half_from_chunk": int(over_half.iloc[0]) if len(over_half) else None,
    }
    if "t_attn_cache_update_ms" in g:
        cols["attn_cache_update_frac"] = float(g.t_attn_cache_update_ms.sum() / g.t_attn_ms.sum())
    return cols


def plot(df: pd.DataFrame, title: str, out: Path) -> Path:
    fps = df.frames_per_chunk / (df.t_chunk_ms / 1000)
    panels = [
        ("KV cache (GiB)", df.kv_bytes / GIB),
        ("Peak memory (GiB)", df.mem_peak_bytes / GIB),
        ("Chunk latency (s)", df.t_chunk_ms / 1000),
        ("Throughput (frames/s)", fps),
    ]
    fig, axes = style.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    policies = sorted(df.policy.unique())
    for ax, (label, values) in zip(axes.flat, panels):
        style.panel_title(ax, label)
        for color, policy in zip(SERIES, policies):
            m = df.policy == policy
            x, y = df.chunk_idx[m], values[m]
            ax.plot(x, y, color=color, label=policy, **LINE)
            if df.oom_chunk[m].notna().any():
                ax.plot(x.iloc[-1], y.iloc[-1], color=color, **OOM_MARKER)
        if label.startswith("Peak") and df.gpu_mem_bytes.notna().any():
            cap = df.gpu_mem_bytes.dropna().iloc[0] / GIB
            ax.axhline(cap, color=TEXT_2, linewidth=1)
            ax.annotate(f"GPU capacity {cap:.0f} GiB", (0, cap), xytext=(2, -12),
                        textcoords="offset points", fontsize=8, color=TEXT_2)
        ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("Chunk index (12 frames = 0.75 s each)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="X", color=TEXT_2, linestyle="none", markersize=8))
    labels.append("CUDA OOM on next chunk")
    return style.finish(fig, title, handles, labels, out)


def plot_attention(df: pd.DataFrame, title: str, out: Path) -> Path:
    """One row per policy: stacked chunk-time breakdown, and attention's share of chunk time."""
    policies = sorted(df.policy.unique())
    fig, axes = style.subplots(len(policies), 2, figsize=(10, 3.4 * len(policies) + 0.6),
                               sharex=True, squeeze=False)
    parts = ["Attention kernel", "KV buffer growth (kv_alloc)", "Everything else"]
    for row, policy in zip(axes, policies):
        g = df[df.policy == policy]
        x = g.chunk_idx
        attn = g.t_attn_ms / 1000
        kv_alloc = g.get("t_kv_alloc_ms", pd.Series(0.0, index=g.index)).fillna(0) / 1000
        rest = (g.t_chunk_ms / 1000 - attn - kv_alloc).clip(lower=0)
        ax_t, ax_s = row
        style.panel_title(ax_t, f"Chunk time breakdown (s) · {policy}")
        ax_t.stackplot(x, attn, kv_alloc, rest, colors=SERIES, labels=parts,
                       edgecolor=style.SURFACE, linewidth=1)
        style.panel_title(ax_s, f"Attention share of chunk time (%) · {policy}")
        share = 100 * attn / (g.t_chunk_ms / 1000)
        ax_s.plot(x, share, color=SERIES[0], **LINE)
        ax_s.axhline(50, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax_s.annotate("50%", (x.iloc[0], 50), xytext=(2, 3), textcoords="offset points",
                      fontsize=8, color=TEXT_2)
        peak = share.idxmax()
        ax_s.annotate(f"peak {share[peak]:.0f}% at chunk {g.chunk_idx[peak]}", (x[peak], share[peak]),
                      xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)
        ax_s.set_ylim(0, 100)
        if g.oom_chunk.notna().any():
            ax_s.plot(x.iloc[-1], share.iloc[-1], color=SERIES[0], **OOM_MARKER)
        ax_t.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Chunk index (12 frames = 0.75 s each)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if df.oom_chunk.notna().any():
        handles.append(plt.Line2D([], [], marker="X", color=TEXT_2, linestyle="none", markersize=8))
        labels.append("CUDA OOM on next chunk")
    return style.finish(fig, title, handles, labels, out)


def make(runs: Path, out: Path, warmup: int = 0) -> list[Path]:
    """Figures + summary.csv for every finished run under `runs`. Returns the files written."""
    df = load_traces(runs, warmup_chunks=warmup)
    if df.empty:
        return []
    df = df.sort_values(RUN_KEYS + ["chunk_idx"]).reset_index(drop=True)
    df["frames_per_chunk"] = df.groupby(RUN_KEYS).frames_total.diff().fillna(df.frames_total)

    out.mkdir(parents=True, exist_ok=True)
    written = [out / "summary.csv"]
    summarize(df).to_csv(written[0], index=False, float_format="%.3f")
    clean = df[df["mode"] == "clean"]
    for (model, gpu), g in clean.groupby(["model", "gpu"], dropna=False):
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        title = f"RQ1 · {model} on {gpu} · {g.workload.iloc[0]} (clean)"
        written.append(plot(g, title, out / f"{tag}.png"))
    instrumented = df[(df["mode"] == "instrumented") & df.get("t_attn_ms", pd.Series(dtype=float)).notna()]
    for (model, gpu), g in instrumented.groupby(["model", "gpu"], dropna=False):
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        title = f"RQ1 · {model} on {gpu} · {g.workload.iloc[0]} · attention (instrumented)"
        written.append(plot_attention(g, title, out / f"{tag}_attention.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq1"))
    ap.add_argument("--warmup", type=int, default=0,
                    help="drop the first N chunks (kept by default: chunk 0 is short)")
    args = ap.parse_args()
    for f in make(args.root, args.out, warmup=args.warmup):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
