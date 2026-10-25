"""RQ1: KV bytes, peak memory, attention share, chunk latency and FPS vs interaction length.

    python analysis/rq1_scaling.py runs/rq1_scaling --out figures/rq1
    python scripts/make_figures.py                      # via configs/figures.yaml

One figure per (model, GPU): KV cache, peak memory (with the GPU's capacity), chunk
latency and FPS against chunk index, one line per policy, OOM chunks marked.
Writes summary.csv next to the figures (the table view of the same numbers).
Latency/FPS come from `clean` runs only; attention share needs `instrumented` runs.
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
    # TODO: attention share = t_attn_ms / t_chunk_ms from instrumented runs (needs core/attn_hooks.py)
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
