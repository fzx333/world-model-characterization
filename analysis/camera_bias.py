"""Camera-following bias: does the model turn left and right by the commanded amount?

    python analysis/camera_bias.py runs/cam_bias --out figures/cam_bias
    python scripts/make_figures.py --only cam_bias

Needs `evaluate.py --scorers camera` on rotation-only runs (configs/experiments/cam_bias.yaml,
cam_bias_upstream.yaml). Each run is split into legs of constant commanded yaw direction; a
leg's gain is generated over commanded yaw change. Legs under MIN_LEG_DEG of commanded yaw
(upstream paths have many tiny ones) are left out: their gain is mostly tracking noise. One panel per base scene: gains of left and right legs, for the
original image and its mirror. A bias in the model keeps right above left (or the reverse) in
both; a bias from the scene's layout flips with the mirror.
Writes legs.csv (one row per leg) and summary.csv (mean gain per scene x image x direction,
and `pooled`: total generated over total commanded yaw, so long legs weigh more).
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

# Workload names: cam_swing_<case>_<first>_m<0|1> (cam_swing.yaml), upstream_cam_<example>_m<0|1>
# (upstream_cam.yaml)
NAME = re.compile(r"_(?P<case>\d+)(?:_(?P<first>left|right))?_m(?P<mirror>[01])$")
MIN_LEG_DEG = 10.0


def legs(cam: pd.DataFrame) -> pd.DataFrame:
    """One row per leg of constant commanded yaw direction, per run."""
    rows = []
    for (wl, policy, seed), g in cam.groupby(["workload", "policy", "seed"]):
        g = g.sort_values("chunk_idx")
        cmd, gen = g.cmd_yaw.to_numpy(), g.gen_yaw.to_numpy()
        step = np.sign(np.round(np.diff(cmd), 6))          # step[i]: chunk i -> i + 1
        m = NAME.search(wl)
        run = {"workload": wl, "policy": policy, "seed": seed, "scene": m["case"] if m else wl,
               "image": "mirrored" if m and m["mirror"] == "1" else "original", "first": m and m["first"]}
        # A leg spans chunks [start, end] over which the commanded yaw keeps one direction.
        bounds = [0] + [i for i in range(1, len(step)) if step[i] != step[i - 1]] + [len(step)]
        n = 0
        for start, end in zip(bounds, bounds[1:]):
            if step[start] == 0 or abs(cmd[end] - cmd[start]) < MIN_LEG_DEG:
                continue
            n += 1
            d_cmd, d_gen = cmd[end] - cmd[start], gen[end] - gen[start]
            rows.append({**run, "leg": n, "direction": "right" if d_cmd > 0 else "left",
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


def make(runs: Path, out: Path) -> list[Path]:
    cam = load_camera(runs)
    if cam.empty:
        return []
    cam = cam[cam["mode"] == "clean"]
    out.mkdir(parents=True, exist_ok=True)
    lg = legs(cam)
    written = [out / "legs.csv", out / "summary.csv"]
    lg.to_csv(written[0], index=False, float_format="%.4f")
    by = lg.groupby(["scene", "image", "direction"])
    summary = by.gain.agg(["count", "mean", "std", "min", "max"])
    summary["pooled"] = by.gen_deg.sum() / by.cmd_deg.sum()
    summary.reset_index().to_csv(written[1], index=False, float_format="%.4f")
    for (model, gpu), g in cam.groupby(["model", "gpu"], dropna=False):
        tag = f"{model}_{str(gpu).replace(' ', '_')}"
        sub = lg[lg.workload.isin(g.workload.unique())]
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
