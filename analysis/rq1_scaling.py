"""RQ1: KV bytes, peak memory, attention share, chunk latency and FPS vs interaction length.

    python analysis/rq1_scaling.py runs/rq1_scaling --out figures/rq1

One figure per (model, GPU): KV cache, peak memory (with the GPU's capacity), chunk
latency and FPS against chunk index, one line per policy, OOM chunks marked.
Writes summary.csv next to the figures (the table view of the same numbers).
Latency/FPS come from `clean` runs only; attention share needs `instrumented` runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from load import load_traces  # noqa: E402

GIB = 2**30
# Reference categorical palette (dataviz skill), fixed order by policy, light surface.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# Chunks just before an OOM run against the allocator limit; leave them out of fitted slopes.
NEAR_OOM = 5


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def _slope(x, y) -> float:
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run: how far it got and how cost grows per chunk."""
    rows = []
    for (model, gpu, policy, mode), g in df.groupby(["model", "gpu", "policy", "mode"], dropna=False):
        g = g.sort_values("chunk_idx")
        oom = g["oom_chunk"].dropna()
        fit = g[g.chunk_idx < oom.iloc[0] - NEAR_OOM] if len(oom) else g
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
        })
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, title: str, out: Path) -> None:
    fps = df.frames_per_chunk / (df.t_chunk_ms / 1000)
    panels = [
        ("KV cache (GiB)", df.kv_bytes / GIB),
        ("Peak memory (GiB)", df.mem_peak_bytes / GIB),
        ("Chunk latency (s)", df.t_chunk_ms / 1000),
        ("Throughput (frames/s)", fps),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, facecolor=SURFACE)
    policies = sorted(df.policy.unique())
    for ax, (label, values) in zip(axes.flat, panels):
        _style(ax)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
        for color, policy in zip(SERIES, policies):
            m = df.policy == policy
            x, y = df.chunk_idx[m], values[m]
            ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", label=policy)
            oom = df.oom_chunk[m].dropna()
            if len(oom):
                ax.plot(x.iloc[-1], y.iloc[-1], marker="X", markersize=9, color=color,
                        markeredgecolor=SURFACE, markeredgewidth=2, linestyle="none")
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
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=len(labels),
               frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq1"))
    ap.add_argument("--warmup", type=int, default=0,
                    help="drop the first N chunks (they are plotted by default: chunk 0 is short)")
    args = ap.parse_args()

    df = load_traces(args.root, warmup_chunks=args.warmup)
    if df.empty:
        raise SystemExit(f"no finished runs under {args.root}")
    df = df.sort_values(["model", "gpu", "policy", "mode", "chunk_idx"]).reset_index(drop=True)
    df["frames_per_chunk"] = df.groupby(["model", "gpu", "policy", "mode"]).frames_total.diff() \
        .fillna(df.frames_total)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(df)
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.3f")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    clean = df[df["mode"] == "clean"]
    for (model, gpu), g in clean.groupby(["model", "gpu"], dropna=False):
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        plot(g, f"RQ1 · {model} on {gpu} · {g.workload.iloc[0]} (clean)", args.out / f"{tag}.png")
        print(f"wrote {args.out / f'{tag}.png'}")
    if "t_attn_ms" in df and df.t_attn_ms.notna().any():
        # TODO: attention share = t_attn_ms / t_chunk_ms from instrumented runs (needs core/attn_hooks.py)
        pass


if __name__ == "__main__":
    main()
