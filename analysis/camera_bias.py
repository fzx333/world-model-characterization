"""Camera-following bias: does the model turn left and right by the commanded amount?

    python analysis/camera_bias.py runs/cam_bias --out figures/cam_bias
    python scripts/make_figures.py --only cam_bias

Needs `evaluate.py --scorers camera` on rotation-only runs (configs/experiments/cam_bias.yaml,
cam_bias_upstream.yaml). Each run is split into legs of constant commanded yaw direction; a
leg's gain is generated over commanded yaw change. Legs under MIN_LEG_DEG of commanded yaw
(upstream paths have many tiny ones) are left out: their gain is mostly tracking noise. One panel per base scene: gains of left and right legs, for the
original image and its mirror. A bias in the model keeps right above left (or the reverse) in
both; a bias from the scene's layout flips with the mirror.
Writes legs.csv (one row per leg) and summary.csv (mean gain per policy x pause x scene x image x
direction, and `pooled`: total generated over total commanded yaw, so long legs weigh more).
With several cache policies (cam_bias_window.yaml) it instead plots gain by leg x cache budget
and writes by_window.csv. A run that OOMs (`full`) ends with a short leg; `chunks` says how long.
With still pauses between legs (cam_bias_pause.yaml) it plots the right-minus-left gap by leg,
one line per pause and one panel per window, and writes by_pause.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import style
from load import load_camera
from style import SERIES, TEXT_2

# Workload names: cam_swing_<case>_<first>_m<0|1> (cam_swing.yaml), cam_pause<n>_<case>_<first>_m<0|1>
# (cam_pause.yaml), upstream_cam_<example>_m<0|1> (upstream_cam.yaml)
NAME = re.compile(r"_(?P<case>\d+)(?:_(?P<first>left|right))?_m(?P<mirror>[01])$")
PAUSE = re.compile(r"^cam_pause(\d+)_")
MIN_LEG_DEG = 10.0


def legs(cam: pd.DataFrame) -> pd.DataFrame:
    """One row per leg of constant commanded yaw direction, per run."""
    rows = []
    for (wl, policy, seed), g in cam.groupby(["workload", "policy", "seed"]):
        g = g.sort_values("chunk_idx")
        cmd, gen = g.cmd_yaw.to_numpy(), g.gen_yaw.to_numpy()
        step = np.sign(np.round(np.diff(cmd), 6))          # step[i]: chunk i -> i + 1
        m, p = NAME.search(wl), PAUSE.search(wl)
        run = {"workload": wl, "policy": policy, "window": g.get("policy_window", pd.Series([np.nan])).iloc[0],
               "seed": seed, "scene": m["case"] if m else wl,
               "image": "mirrored" if m and m["mirror"] == "1" else "original", "first": m and m["first"],
               "pause": int(p[1]) if p else 0}
        # A leg spans chunks [start, end] over which the commanded yaw keeps one direction.
        bounds = [0] + [i for i in range(1, len(step)) if step[i] != step[i - 1]] + [len(step)]
        n = 0
        for start, end in zip(bounds, bounds[1:]):
            if step[start] == 0 or abs(cmd[end] - cmd[start]) < MIN_LEG_DEG:
                continue
            n += 1
            d_cmd, d_gen = cmd[end] - cmd[start], gen[end] - gen[start]
            rows.append({**run, "leg": n, "chunks": end - start, "direction": "right" if d_cmd > 0 else "left",
                         "cmd_deg": d_cmd, "gen_deg": d_gen, "gain": d_gen / d_cmd})
    return pd.DataFrame(rows)


def plot(lg: pd.DataFrame, title: str, out: Path) -> Path:
    scenes = sorted(lg.scene.unique())
    fig, axes = style.subplots(1, len(scenes), figsize=(5 * len(scenes), 4.4), sharey=True, squeeze=False)
    images = ["original", "mirrored"]
    colors = {"left": SERIES[0], "right": SERIES[1]}
    for ax, scene in zip(axes[0], scenes):
        g = lg[lg.scene == scene]
        style.panel_title(ax, f"Scene {scene} · {g.workload.nunique()} sessions x {g.seed.nunique()} seeds")
        for direction, dx in (("left", -0.12), ("right", 0.12)):
            for xi, image in enumerate(images):
                v = g[(g.direction == direction) & (g.image == image)].gain
                if v.empty:
                    continue
                jitter = np.linspace(-0.05, 0.05, len(v))
                ax.plot(xi + dx + jitter, v, "o", color=colors[direction], alpha=0.45, markersize=5,
                        markeredgewidth=0)
                ax.plot([xi + dx - 0.08, xi + dx + 0.08], [v.mean()] * 2, color=colors[direction], linewidth=3,
                        solid_capstyle="round", label=f"{direction} turns (mean)" if xi == 0 else None)
        ax.axhline(1, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("as commanded", (1.45, 1), xytext=(0, 3), textcoords="offset points", ha="right",
                    fontsize=8, color=TEXT_2)
        ax.set_xticks(range(len(images)))
        ax.set_xticklabels(["original image", "mirrored image"], fontsize=9)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(bottom=min(0.0, lg.gain.min() - 0.05))   # gains < 0: turned the wrong way
    axes[0, 0].set_ylabel("Turn gain (generated / commanded yaw)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    return style.finish(fig, title, handles, labels, out)


def by_window(lg: pd.DataFrame) -> pd.DataFrame:
    """Mean gain per cache policy x leg x direction (all scenes, images and seeds)."""
    by = lg.groupby(["policy", "window", "leg", "direction"], dropna=False)
    out = by.gain.agg(["count", "mean", "std"])
    out["chunks"] = by.chunks.mean()
    return out.reset_index()


def plot_windows(lg: pd.DataFrame, title: str, out: Path) -> Path:
    """One panel per leg: gain of left and right turns against cache budget (sink_window by
    window, then full). A short leg (run ended by OOM) gets a hollow marker."""
    pol = lg.drop_duplicates("policy")
    order = sorted(pol.policy, key=lambda p: (p.startswith("full"), pol.set_index("policy").window.get(p) or 0))
    win = pol.set_index("policy").window
    labels = [f"{int(win[p])}" if pd.notna(win[p]) else p for p in order]
    bw = by_window(lg)
    full_len = lg.groupby("leg").chunks.max()
    legs_ = sorted(lg.leg.unique())
    fig, axes = style.subplots(1, len(legs_), figsize=(3.6 * len(legs_), 4.2), sharey=True, squeeze=False)
    colors = {"left": SERIES[0], "right": SERIES[1]}
    for ax, leg in zip(axes[0], legs_):
        style.panel_title(ax, f"Leg {leg}" + (" (first turn)" if leg == 1 else ""))
        for direction in ("left", "right"):
            g = bw[(bw.leg == leg) & (bw.direction == direction)].set_index("policy").reindex(order)
            x = np.arange(len(order))
            ax.plot(x, g["mean"], color=colors[direction], label=f"{direction} turns", **style.LINE)
            short = (g.chunks < full_len[leg]).to_numpy()
            ax.plot(x[~short], g["mean"][~short], "o", color=colors[direction], markersize=5)
            ax.plot(x[short], g["mean"][short], "o", color=colors[direction], markersize=6,
                    markerfacecolor=style.SURFACE, markeredgewidth=1.5)
            ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=colors[direction], alpha=0.12,
                            linewidth=0)
        # windows >= one leg (10 chunks) hold the whole previous leg
        split = next((i for i, p in enumerate(order) if not pd.notna(win[p]) or win[p] >= full_len.max()), None)
        if split:
            ax.axvline(split - 0.5, color=TEXT_2, linewidth=1, linestyle=(0, (1, 3)))
            ax.annotate("holds a whole leg →", (split - 0.45, 1), xycoords=("data", "axes fraction"),
                        va="top", fontsize=7, color=TEXT_2)
        ax.axhline(1, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("sink_window window (chunks)", fontsize=9, color=TEXT_2)
    axes[0, 0].set_ylabel("Turn gain (generated / commanded yaw)", fontsize=9, color=TEXT_2)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    return style.finish(fig, title, handles, lbls, out)


def by_pause(lg: pd.DataFrame) -> pd.DataFrame:
    """Mean gain of left and right legs, and right - left, per window x pause x leg."""
    g = lg.groupby(["window", "pause", "leg", "direction"]).gain.agg(["count", "mean"]).unstack("direction")
    g.columns = [f"{d}_{stat}" for stat, d in g.columns]
    g["gap"] = g.right_mean - g.left_mean
    return g.reset_index()


def plot_pause(lg: pd.DataFrame, title: str, out: Path) -> Path:
    """One panel per window: right - left gain gap by leg, one line per pause length. Pauses
    longer than the window (the previous turn is evicted before the next leg) are solid."""
    bp = by_pause(lg)
    windows, pauses = sorted(bp.window.unique()), sorted(bp.pause.unique())
    fig, axes = style.subplots(1, len(windows), figsize=(4 * len(windows), 4.2), sharey=True, squeeze=False)
    for ax, w in zip(axes[0], windows):
        style.panel_title(ax, f"window {int(w)}")
        for color, pause in zip(SERIES, pauses):
            g = bp[(bp.window == w) & (bp.pause == pause)]
            evicts = pause > w
            ax.plot(g.leg, g.gap, "o", color=color, linestyle="-" if evicts else (0, (4, 2)),
                    label=f"pause {pause}" + (" (no pause)" if pause == 0 else ""), markersize=5,
                    **{k: v for k, v in style.LINE.items() if k != "solid_capstyle"})
        ax.axhline(0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("symmetric", (1, 0), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                    textcoords="offset points", ha="right", fontsize=8, color=TEXT_2)
        ax.set_xticks(sorted(bp.leg.unique()))
        ax.set_xlabel("leg (solid: pause > window)", fontsize=9, color=TEXT_2)
    axes[0, 0].set_ylabel("Right - left turn gain", fontsize=9, color=TEXT_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    return style.finish(fig, title, handles, labels, out)


def make(runs: Path, out: Path) -> list[Path]:
    cam = load_camera(runs)
    if cam.empty:
        return []
    cam = cam[cam["mode"] == "clean"]
    out.mkdir(parents=True, exist_ok=True)
    lg = legs(cam)
    written = [out / "legs.csv", out / "summary.csv"]
    lg.to_csv(written[0], index=False, float_format="%.4f")
    by = lg.groupby(["policy", "pause", "scene", "image", "direction"])
    summary = by.gain.agg(["count", "mean", "std", "min", "max"])
    summary["pooled"] = by.gen_deg.sum() / by.cmd_deg.sum()
    summary.reset_index().to_csv(written[1], index=False, float_format="%.4f")
    pauses = lg.pause.nunique() > 1
    windows = lg.policy.nunique() > 1 and not pauses
    if pauses:
        written.append(out / "by_pause.csv")
        by_pause(lg).to_csv(written[-1], index=False, float_format="%.4f")
    elif windows:
        written.append(out / "by_window.csv")
        by_window(lg).to_csv(written[-1], index=False, float_format="%.4f")
    for (model, gpu), g in cam.groupby(["model", "gpu"], dropna=False):
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        sub = lg[lg.workload.isin(g.workload.unique())]
        if pauses:
            written.append(plot_pause(sub, f"Camera following · {model} on {gpu} · does a still pause "
                                      "reset the left/right bias? (clean)", out / f"{tag}_pause.png"))
        elif windows:
            written.append(plot_windows(sub, f"Camera following · {model} on {gpu} · turn gain by leg and "
                                        "cache budget (clean; mean ± sd)", out / f"{tag}_window.png"))
        else:
            written.append(plot(sub, f"Camera following · {model} on {gpu} · turn gain by direction (clean)",
                                out / f"{tag}.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/cam_bias"))
    args = ap.parse_args()
    for f in make(args.root, args.out):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
