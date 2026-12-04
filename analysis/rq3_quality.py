"""RQ3 (a): WBench tier-1 quality per chunk for the retention rules. Step A1: the sensitivity gate.

    python analysis/rq3_quality.py runs/rq2_sweep --out figures/rq3_quality_gate
    python scripts/make_figures.py --only rq3_quality_gate

Gate (docs/results/rq3.md, "Step A1"; fixed before the gate set was scored). Data outside the A2 decision set: `rq2_sweep`,
seed 0, the 20 loops, scored with `evaluate.py --scorers wbench` (stride 1, every chunk). Per session the mean of a metric's
per-chunk values over the decision window (LingBot 38-60 = A2's W; Matrix-Game 45-60, its loop stages' window); rows are paired
differences over the 20 scenes:
  G (decides, both models) = `sink_window` 1+4 - `sink_window` 1+32: the same 8x budget step for both models.
  N (Matrix-Game, reported) = `native` - `full`.
A metric passes for a model if G's two-sided paired t-test p, Holm-adjusted over the GATE_METRICS, is < 0.05; one that fails takes
no part in that model's A2 decisions (reported only). Margin for A2: `margin` = |mean G| / log2(33 / 5), the change of one budget
doubling if the metric is linear in log2(budget) between 5 and 33 past chunks. Other windows (`all` = 1-60; LingBot E = 10-29)
are reported, not used. `motion_r`: per-scene correlation of G on the metric with G on `flow_top5` (a video that moves less looks
more consistent; RQ2 pitfall), reported.

Files: gate.csv (one row per model x row x window x metric), scene_values.csv, gate_curves.png.

A2 (`--part a2`; docs/results/rq3.md, "A2 rule"; fixed after the gate, before any A2 video was scored). The 1+2+k rule against
`sink_window` at equal budget B in {9, 17, 33}, scored with `evaluate.py --scorers wbench --wbench-stride 2` on A100s:
  LingBot, W = 38-60: 9 = stage 24 (1+2+6 vs 1+8), 17 = stage 23 (1+2+14 vs 1+16), 33 = stage 25 + stage 26 batch 1 (1+2+30 vs 1+32,
  two sessions per scene); `full` of the same session (rq3_lingbot61 / rq3_lingbot61_held). Unit: the scene (mean of its sessions).
  Matrix-Game, seed 0: the 20 loops over 45-60 and the 20 out-and-back scenes over the return 141-239; 9 = 1+2+6, 17 = 1+4+12 (loops;
  1+2+14 was never run there) / 1+2+14 (out-and-back), 33 = 1+2+30, vs `sink_window` 1+8 / 1+16 / 1+32. Unit: the scene.
Rows per model and budget: R = rule - `sink_window` (decides for the primary metrics), F_rule = rule - `full`, F_sw = `sink_window` -
`full` (reported). Primary metrics: `bg_clip_first` (drift from the opening view) and `imaging_quality` (per-frame quality), Holm over
the 6 R rows of a model. Reading per row: Holm p < 0.05 -> shown (sign); else CI inside +-margin (gate.csv) -> equivalent; else |mean|
>= margin and >= 80% of the scenes on its side -> same direction, not shown; else no difference shown. Secondary metrics (gate-passing,
not motion-confounded) are read the same way with unadjusted p, reported. `flow_top5` R row: if p < 0.05, a primary verdict is
marked "(motion differs)".

A2 files: a2_scene_values.csv, a2_rows.csv, a2_verdict.csv, a2_curves.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_lingbot17_split as s21  # noqa: E402
import rq3_retention as r  # noqa: E402
import style  # noqa: E402
from load import load_wbench  # noqa: E402

SW4, SW32 = "sink_window-sink1-window4", "sink_window-sink1-window32"
GATE_ROWS = {  # (model, row) -> (small-budget arm, large-budget arm), and whether the row decides
    ("lingbot", "G"): (SW4, SW32, True),
    ("matrixgame", "G"): (SW4, SW32, True),
    ("matrixgame", "N"): ("native", "full", False),
}
DECISION_WINDOW = {"lingbot": (38, 60), "matrixgame": (45, 60)}
OTHER_WINDOWS = {"lingbot": {"E": (10, 29), "all": (1, 60)}, "matrixgame": {"all": (1, 60)}}
GATE_METRICS = ("bg_clip_first", "bg_clip_adj", "background_consistency", "sc_clip_first", "sc_dinov2_adj",
                "subject_consistency", "imaging_quality", "aesthetic_quality", "temporal_flickering", "motion_smoothness",
                "flow_top5")
REPORTED_METRICS = ("dynamic_degree",)        # a thresholded count; Matrix-Game is never "dynamic" (A0)
DOUBLINGS = float(np.log2(33 / 5))
ALPHA = 0.05


def scene_values(wbd: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, row, window, workload, metric): the small arm's and the large arm's window means and G."""
    out = []
    loops = wbd[wbd.workload.str.startswith("rq2_loop_") & (wbd["seed"] == 0) & (wbd["mode"] == "clean")]
    for (model, row), (small, large, _) in GATE_ROWS.items():
        d = loops[loops.model == model]
        wins = {"W": DECISION_WINDOW[model], **OTHER_WINDOWS[model]}
        for win, (a, b) in wins.items():
            w = d[(d.chunk >= a) & (d.chunk <= b)]
            for metric in GATE_METRICS + REPORTED_METRICS:
                if metric not in w:
                    continue
                means = w.groupby(["workload", "policy"])[metric].mean().unstack("policy")
                if small not in means or large not in means:
                    continue
                means = means[[small, large]].dropna()
                for wl, v in means.iterrows():
                    out.append({"model": model, "row": row, "window": win, "workload": wl, "metric": metric,
                                "small": v[small], "large": v[large], "diff": v[small] - v[large]})
    return pd.DataFrame(out)


def gate_table(sv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, row, win), g in sv.groupby(["model", "row", "window"], sort=False):
        flow = g[g.metric == "flow_top5"].set_index("workload")["diff"]
        for metric, m in g.groupby("metric", sort=False):
            x = m["diff"].to_numpy()
            lo, hi = r.t_ci(x)
            mean, sd = float(x.mean()), float(x.std(ddof=1))
            motion = m.set_index("workload")["diff"].align(flow, join="inner")
            rows.append({"model": model, "row": row, "window": win, "metric": metric, "n": len(x),
                         "small": float(m.small.mean()), "large": float(m.large.mean()), "mean": mean, "ci_lo": lo,
                         "ci_hi": hi, "sd": sd, "dz": mean / sd if sd > 0 else np.nan, "p": s21.t_p(x),
                         "same_side": float((np.sign(x) == np.sign(mean)).mean()),
                         "motion_r": float(np.corrcoef(*motion)[0, 1]) if metric != "flow_top5" and len(motion[0]) > 2 else np.nan,
                         "margin": abs(mean) / DOUBLINGS})
    t = pd.DataFrame(rows)
    t["decides"] = [GATE_ROWS[(m, rw)][2] and w == "W" and met in GATE_METRICS
                    for m, rw, w, met in zip(t.model, t.row, t.window, t.metric)]
    t["p_holm"] = np.nan
    for _, idx in t[t.decides].groupby("model").groups.items():
        t.loc[idx, "p_holm"] = s21.holm(t.loc[idx, "p"].tolist())
    t["passes"] = t.decides & (t.p_holm < ALPHA)
    return t


CURVE_METRICS = ("bg_clip_first", "background_consistency", "imaging_quality", "aesthetic_quality", "flow_top5")


def curves_figure(wbd: pd.DataFrame, out: Path) -> Path:
    loops = wbd[wbd.workload.str.startswith("rq2_loop_") & (wbd["seed"] == 0) & (wbd["mode"] == "clean")]
    keys = list(GATE_ROWS)
    fig, axes = style.subplots(len(keys), len(CURVE_METRICS), figsize=(3.0 * len(CURVE_METRICS), 2.4 * len(keys)),
                               squeeze=False)
    handles = None
    for i, (model, row) in enumerate(keys):
        small, large, _ = GATE_ROWS[(model, row)]
        d = loops[loops.model == model]
        a, b = DECISION_WINDOW[model]
        for j, metric in enumerate(CURVE_METRICS):
            ax = axes[i, j]
            hs = []
            for k, pol in enumerate((small, large)):
                c = d[d.policy == pol].groupby("chunk")[metric].mean()
                hs.append(ax.plot(c.index, c.values, color=style.SERIES[k], **style.LINE)[0])
            ax.axvspan(a, b, color=style.GRID, alpha=0.5, linewidth=0)
            style.panel_title(ax, f"{model} {row}: {metric}")
            if i == len(keys) - 1:
                ax.set_xlabel("chunk", color=style.TEXT_2, fontsize=9)
            handles = handles or hs
    return style.finish(fig, "WBench tier-1 per chunk, rq2_sweep loops (mean of 20 scenes); shaded: decision window",
                        handles, ["smaller budget (1+4 / native)", "larger budget (1+32 / full)"], out / "gate_curves.png")


# ---------------------------------------------------------------- A2: the rule's quality

GAP = "coverage-k{k}-per_sceneTrue-sink1-spreadgap-window{w}"
SW = "sink_window-sink1-window{w}"
# (model, budget) -> arm -> list of (root, policy tag); `full` matched to each session by (workload, seed).
A2_ARMS = {
    ("lingbot", 9): {"rule": [("rq3_lingbot9", GAP.format(k=6, w=2))], "sw": [("rq3_lingbot9", SW.format(w=8))],
                     "full": [("rq3_lingbot61", "full")]},
    ("lingbot", 17): {"rule": [("rq3_lingbot61", GAP.format(k=14, w=2))], "sw": [("rq3_lingbot61", SW.format(w=16))],
                      "full": [("rq3_lingbot61", "full")]},
    ("lingbot", 33): {"rule": [("rq3_lingbot33", GAP.format(k=30, w=2)), ("rq3_lingbot33_held", GAP.format(k=30, w=2))],
                      "sw": [("rq3_lingbot33", SW.format(w=32)), ("rq3_lingbot33_held", SW.format(w=32))],
                      "full": [("rq3_lingbot61", "full"), ("rq3_lingbot61_held", "full")]},
}
_MG_RULE = {9: {"loop": GAP.format(k=6, w=2), "oab": GAP.format(k=6, w=2)},
            17: {"loop": GAP.format(k=12, w=4), "oab": GAP.format(k=14, w=2)},
            33: {"loop": GAP.format(k=30, w=2), "oab": GAP.format(k=30, w=2)}}
for _b, _w in ((9, 8), (17, 16), (33, 32)):
    A2_ARMS[("matrixgame", _b)] = {
        "rule": [("rq3_retention", _MG_RULE[_b]["loop"]), ("rq3_retention_oab", _MG_RULE[_b]["oab"])],
        "sw": [("rq2_sweep", SW.format(w=_w)), ("rq3_retention_oab", SW.format(w=_w))],
        "full": [("rq2_sweep", "full"), ("rq3_retention_oab", "full")]}
A2_WINDOW = {("lingbot", "loop"): (38, 60), ("lingbot", "oab"): (38, 60),
             ("matrixgame", "loop"): (45, 60), ("matrixgame", "oab"): (141, 239)}
A2_SEED0 = {"matrixgame"}                     # Matrix-Game: seed 0 only (its stages' sessions)
PRIMARY = ("bg_clip_first", "imaging_quality")
SECONDARY = {"lingbot": ("sc_clip_first", "background_consistency", "subject_consistency"),
             "matrixgame": ("sc_clip_first", "aesthetic_quality")}   # gate-passing, |motion_r| < 0.5
CHECK = ("flow_top5",)
EXPECTED_UNITS = 40
SIDE = 0.8


def shape(workload: str) -> str:
    return "loop" if "loop" in workload else "oab"


A2_STRIDE = 2      # every A2 value is read from the saved terms at this stride, whatever stride a run was scored at


def _chunk_values(run: Path, window: tuple[int, int]) -> dict[str, dict[str, float]]:
    """Per-chunk values in `window` at A2_STRIDE: from wbench_terms.npz (so runs scored at stride 1, e.g. the gate's, read the
    same as stride-2 runs; equal to a real stride-2 scoring to <= 2e-5, step A1 C2), else eval.json's (synthetic tests)."""
    import json

    from wmh.eval import wbench_metrics as wbm
    chunks = set(range(window[0], window[1] + 1))
    if (run / wbm.TERMS_FILE).exists():
        return wbm.terms_to_chunks(wbm.load_terms(run), wbm.read_frames_total(run), chunks, A2_STRIDE)
    with open(run / "eval.json") as f:
        wbs = json.load(f).get("wbench") or {}
    return {m: {c: x for c, x in v.items() if int(c) in chunks} for m, v in wbs.get("chunks", {}).items()}


def _session_values(root: Path, model: str, tag: str, metrics) -> pd.DataFrame:
    """(workload, seed) -> window mean per metric, for the clean runs of `tag` under `root` that have wbench scores."""
    import json
    rows = []
    for ev in sorted((root / model).glob(f"*/{tag}/clean-seed*/eval.json")):
        with open(ev) as f:
            if "wbench" not in json.load(f):
                continue
        wl, seed = ev.parent.parent.parent.name, int(ev.parent.name.rsplit("seed", 1)[1])
        if model in A2_SEED0 and seed != 0:
            continue
        per = _chunk_values(ev.parent, A2_WINDOW[(model, shape(wl))])
        row = {"workload": wl, "seed": seed, "root": root.name}
        for m in metrics:
            v = list(per.get(m, {}).values())
            row[m] = float(np.mean(v)) if v else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def a2_scene_values(runs_root: Path) -> pd.DataFrame:
    """One row per (model, budget, scene): rule / sw / full means of each metric over its sessions."""
    metrics = sorted(set(PRIMARY) | {m for v in SECONDARY.values() for m in v} | set(CHECK))
    out = []
    for (model, budget), arms in A2_ARMS.items():
        vals = {}
        for arm, sources in arms.items():
            parts = [_session_values(runs_root / root, model, tag, metrics) for root, tag in sources]
            parts = [p for p in parts if len(p)]
            vals[arm] = pd.concat(parts).drop_duplicates(["workload", "seed"]) if parts else pd.DataFrame()
        if any(not len(v) for v in vals.values()):
            continue
        key = ["workload", "seed"]
        s = vals["rule"].merge(vals["sw"], on=key, suffixes=("", "_sw"))
        s = s.merge(vals["full"], on=key, suffixes=("", "_full"))
        for wl, g in s.groupby("workload"):
            row = {"model": model, "budget": budget, "workload": wl, "shape": shape(wl), "sessions": len(g)}
            for m in metrics:
                row.update({f"{m}__rule": g[m].mean(), f"{m}__sw": g[f"{m}_sw"].mean(), f"{m}__full": g[f"{m}_full"].mean()})
            out.append(row)
    return pd.DataFrame(out)


def read_row(x: np.ndarray, p: float, margin: float) -> tuple[str, float, float]:
    x = np.asarray(x, float)
    lo, hi = r.t_ci(x)
    m = float(x.mean())
    if p < ALPHA:
        return ("shown > 0" if m > 0 else "shown < 0"), lo, hi
    if -margin <= lo and hi <= margin:
        return "equivalent", lo, hi
    if abs(m) >= margin and (np.sign(x) == np.sign(m)).mean() >= SIDE:
        return "same direction, not shown", lo, hi
    return "no difference shown", lo, hi


def a2_rows(sv: pd.DataFrame, margins: pd.DataFrame) -> pd.DataFrame:
    """`margins`: gate.csv rows (model, metric, margin) of the deciding G row in W."""
    mg = margins.set_index(["model", "metric"])["margin"]
    rows = []
    for (model, budget), g in sv.groupby(["model", "budget"]):
        for metric in PRIMARY + SECONDARY[model] + CHECK:
            for name, (a, b) in {"R": ("rule", "sw"), "F_rule": ("rule", "full"), "F_sw": ("sw", "full")}.items():
                for subset, h in (("all", g), ("loop", g[g["shape"] == "loop"]), ("oab", g[g["shape"] == "oab"])):
                    x = (h[f"{metric}__{a}"] - h[f"{metric}__{b}"]).dropna().to_numpy()
                    if len(x) < 2:
                        continue
                    lo, hi = r.t_ci(x)
                    rows.append({"model": model, "budget": budget, "row": name, "metric": metric, "subset": subset,
                                 "n": len(x), "mean": float(x.mean()), "ci_lo": lo, "ci_hi": hi, "sd": float(x.std(ddof=1)),
                                 "p": s21.t_p(x), "same_side": float((np.sign(x) == np.sign(x.mean())).mean()),
                                 "margin": float(mg.get((model, metric), np.nan)),
                                 "role": "primary" if metric in PRIMARY else "check" if metric in CHECK else "secondary",
                                 "_x": x})
    t = pd.DataFrame(rows)
    t["decides"] = (t.role == "primary") & (t.row == "R") & (t.subset == "all")
    t["p_holm"] = t["p"]
    for _, idx in t[t.decides].groupby("model").groups.items():
        t.loc[idx, "p_holm"] = s21.holm(t.loc[idx, "p"].tolist())
    t["reading"] = [read_row(x, ph if dec else p, mgn)[0] if np.isfinite(mgn) else ("shown" if p < ALPHA else "-")
                    for x, p, ph, dec, mgn in zip(t._x, t.p, t.p_holm, t.decides, t.margin)]
    return t.drop(columns="_x")


QUALITY_TEXT = {"shown > 0": "the rule has higher frame quality", "shown < 0": "the rule costs frame quality",
                "equivalent": "no frame-quality difference (within one budget doubling)"}
DRIFT_TEXT = {"shown > 0": "the rule stays closer to the opening view", "shown < 0": "the rule drifts further from the opening view",
              "equivalent": "no drift difference (within one budget doubling)"}


def a2_verdict(rows: pd.DataFrame, checks_ok: bool = True) -> pd.DataFrame:
    out = []
    d = rows[rows.decides]
    flow = rows[(rows.metric == "flow_top5") & (rows.row == "R") & (rows.subset == "all")].set_index(["model", "budget"])
    for (model, budget), g in d.groupby(["model", "budget"]):
        g = g.set_index("metric")
        moved = (model, budget) in flow.index and flow.loc[(model, budget), "p"] < ALPHA
        tail = " (motion differs)" if moved else ""
        rd = {m: g.loc[m, "reading"] for m in PRIMARY}
        out.append({"model": model, "budget": budget,
                    "quality_verdict": "gate failed" if not checks_ok else QUALITY_TEXT.get(rd["imaging_quality"], "not told apart") +
                    (tail if rd["imaging_quality"].startswith("shown") else ""),
                    "drift_verdict": "gate failed" if not checks_ok else DRIFT_TEXT.get(rd["bg_clip_first"], "not told apart") +
                    (tail if rd["bg_clip_first"].startswith("shown") else ""),
                    "units": int(g.n.min()), "units_ok": int(g.n.min()) == EXPECTED_UNITS})
    return pd.DataFrame(out)


def make(runs: Path, out: Path, part: str = "gate", gate: Path | None = None, runs_root: Path | None = None, **_) -> list[Path]:
    if part == "a2":
        return make_a2(r._abs(runs_root or runs), r._abs(out), r._abs(gate or "figures/rq3_quality_gate/gate.csv"))
    runs, out = r._abs(runs), r._abs(out)
    out.mkdir(parents=True, exist_ok=True)
    wbd = load_wbench(runs)
    if not len(wbd):
        return []
    sv = scene_values(wbd)
    if not len(sv):
        return []
    written = []
    for df, name in ((sv, "scene_values.csv"), (gate_table(sv), "gate.csv")):
        df.to_csv(out / name, index=False, float_format="%.5g")
        written.append(out / name)
    written.append(curves_figure(wbd, out))
    return written


def make_a2(runs_root: Path, out: Path, gate_csv: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    sv = a2_scene_values(runs_root)
    if not len(sv):
        return []
    g = pd.read_csv(gate_csv)
    margins = g[(g.row == "G") & (g.window == "W")][["model", "metric", "margin"]]
    rows = a2_rows(sv, margins)
    verdict = a2_verdict(rows)
    written = []
    for df, name in ((sv, "a2_scene_values.csv"), (rows, "a2_rows.csv"), (verdict, "a2_verdict.csv")):
        df.to_csv(out / name, index=False, float_format="%.5g")
        written.append(out / name)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_quality_gate"))
    ap.add_argument("--part", choices=("gate", "a2"), default="gate")
    ap.add_argument("--gate", type=Path, default=None, help="a2: the gate's gate.csv (margins)")
    args = ap.parse_args()
    for p in make(args.runs, args.out, part=args.part, gate=args.gate, runs_root=args.runs if args.part == "a2" else None):
        print(p)


if __name__ == "__main__":
    main()
