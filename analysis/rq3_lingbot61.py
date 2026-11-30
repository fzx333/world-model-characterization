"""RQ3 phase B stage 22: the host-streamed LingBot `full` reference (measured) and the plan of the 61-chunk sweep (pre-run).

    python analysis/rq3_lingbot61.py runs/rq3_lingbot_full61 --out figures/rq3_lingbot61
    python scripts/make_figures.py --only rq3_lingbot61

Measured, from the 61-chunk session (`runs`), its 12-GPU-chunk twin (`twin_runs`), the 38-chunk gate (`gate_runs`) and stage
20's all-GPU `full` of the same session (`ref_runs`):
  checks.csv    keyframe files byte-identical between them
  session.csv   per chunk: time, GPU KV, peak, host KV, RSS of each run (the timing of the twin and the gate are reported only)
Plan (the sweep is not run here):
  kept.csv      simulated kept sets of the arms at 17, own seeds, windows 18-37 / 38-60 and parts of it
  scatter.csv   session SD of the contrasts by window (stages 20-21), Matrix-Game's own by window, LingBot seed 0 against 1+32
  mde.csv, power.csv   40 and 20 sessions, per decision row, Holm over three rows
  cost.csv      B200-h of the sweep from the measured times, per arm and per plan
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rq3_lingbot17 as s20
import rq3_lingbot17_split as s21
import rq3_retention as r
import style
from load import load_fidelity, load_traces

from simulate_kept import simulate  # s21 put scripts/rq3 on the path

ARMS = {**s21.CFG, "w12": {"name": "coverage", "sink": 1, "window": 12, "k": 4, "spread": "gap", "per_scene": True}}
LABELS = {**s21.LABELS, "w12": "1+12+4"}
WINDOWS = {"18-37": (18, 37), "28-37": (28, 37), "38-60": (38, 60), "38-48": (38, 48), "49-60": (49, 60), "45-60": (45, 60)}
CONTRASTS = [("w2", "sw17"), ("w8", "w2"), ("w12", "w2"), ("w4", "w2"), ("w8", "w4"), ("w12", "sw17")]
TAGS = {**s21.TAGS, "w12": "coverage-k4-per_sceneTrue-sink1-spreadgap-window12"}
OVERHEAD_S = 40.0                                # seconds per run outside the chunks (reset, VAE encode, video), stages 20-21
LOADS_H = 8 * 160 / 3600                   # 8 shards: model load and the cache tests


# ---- measured -----------------------------------------------------------------------------------------------------------

def _keyframes(run: Path) -> dict[int, bytes]:
    return {int(p.stem.removeprefix("chunk")): p.read_bytes() for p in (run / "keyframes").glob("chunk*.png")}


def checks(runs: Path, twin: Path, gate: Path, ref: Path) -> pd.DataFrame:
    rows = []
    for run in sorted(p.parent for p in runs.rglob("DONE")):
        rel = run.relative_to(runs)
        a = _keyframes(run)
        for label, x, y, last in (("gate (4 GPU chunks) = stage 20's all-GPU full", _keyframes(gate / rel), _keyframes(ref / rel), 37),
                                  ("28 GPU chunks = stage 20's all-GPU full", a, _keyframes(ref / rel), 37),
                                  ("12 GPU chunks = 28 GPU chunks", _keyframes(twin / rel), a, 60)):
            same = [c for c in range(last + 1) if c in x and c in y and x[c] == y[c]]
            rows.append({"check": label, "session": str(rel), "chunks": f"0-{last}", "files": last + 1, "identical": len(same)})
    return pd.DataFrame(rows)


def session_table(roots: dict[str, Path], rel: list[str]) -> pd.DataFrame:
    out = []
    for name, root in roots.items():
        t = load_traces(root) if root.exists() else pd.DataFrame()
        if t.empty:
            continue
        t = t[t.run_id.str.split("/", n=1).str[1].isin(rel)] if "run_id" in t else t
        for _, x in t.sort_values("chunk_idx").iterrows():
            out.append({"run": name, "chunk": int(x.chunk_idx), "s": x.t_chunk_ms / 1e3, "gpu_kv_gib": x.kv_bytes / style.GIB,
                        "peak_gib": x.mem_peak_bytes / style.GIB, "reserved_gib": x.mem_reserved_bytes / style.GIB,
                        "host_kv_gib": x.get("host_kv_bytes", np.nan) / style.GIB if pd.notna(x.get("host_kv_bytes", np.nan)) else 0.0,
                        "host_rss_gib": x.get("host_rss_bytes", np.nan) / style.GIB})
    return pd.DataFrame(out)


# ---- plan ---------------------------------------------------------------------------------------------------------------

def kept_table() -> pd.DataFrame:
    seeds = s21.seeds_map()
    hist = {a: {w: simulate(cfg, w, s, 61) for w, s in seeds.items()} for a, cfg in ARMS.items()}
    rows = []
    for win, (lo, hi) in WINDOWS.items():
        for a, h in hist.items():
            dist, hole, run, share, scene = [], [], [], [], []
            for w, hh in h.items():
                n0 = len(dist)
                for c in range(lo, hi + 1):
                    kept = set(hh[c])
                    d = np.abs(np.arange(c)[:, None] - np.asarray(hh[c])[None]).min(1)
                    dist.append(d.mean())
                    hole.append(d.max())
                    n = 0
                    while c - 1 - n in kept:
                        n += 1
                    run.append(n)
                    share.append(len(kept & set(hist["w2"][w][c])))
                scene.append(np.mean(dist[n0:]))
            rows.append({"window": win, "arm": LABELS[a], "dist_to_kept_mean": np.mean(dist), "dist_lo": min(scene), "dist_hi": max(scene),
                         "farthest_past_chunk_mean": np.mean(hole), "contiguous_recent_mean": np.mean(run),
                         "kept_shared_with_1+2+14": np.mean(share), "distinct_sets_at_end": len({tuple(x[hi]) for x in h.values()})})
    return pd.DataFrame(rows)


def _arm_rows(f: pd.DataFrame, model: str, seed_zero: bool) -> pd.DataFrame:
    tag = {v: k for k, v in TAGS.items()}
    g = f[(f.model == model) & (f["mode"] == "clean") & (f.ref_policy == s21.FULL) & (f.ref_seed == f.seed) & f.policy.isin(tag)
          & ((f.seed == 0) == seed_zero)].drop_duplicates(["workload", "seed", "policy", "chunk"])
    return g.assign(arm=g.policy.map(tag))


def scatter_table(s20_runs: Path, s21_runs: Path, loops: Path, oab: Path, base: Path) -> pd.DataFrame:
    rows = []

    def add(label: str, g: pd.DataFrame, win: str, n_min: int = 10) -> None:
        a, b = WINDOWS[win]
        t = g[g.chunk.between(a, b)].groupby(["workload", "arm"]).lpips.mean().unstack()
        for x, y in CONTRASTS:
            if x in t and y in t:
                d = (t[x] - t[y]).dropna()
                if len(d) >= n_min:
                    rows.append({"data": label, "window": win, "contrast": f"{LABELS[x]} - {LABELS[y]}", "sessions": len(d),
                                 "mean": d.mean(), "sd": d.std(ddof=1)})

    ling = pd.concat([_arm_rows(load_fidelity(p), "lingbot", False) for p in (s20_runs, s21_runs)])
    for win in ("18-37", "28-37"):
        add("LingBot, 40 own-seed sessions, against full", ling, win)
    b = load_fidelity(base)
    for label, root, prefix in (("Matrix-Game, loops, seed 0", loops, ("rq2_loop",)),
                                ("Matrix-Game, out-and-back, seed 0", oab, ("rq2_oab", "rq3_oab"))):
        g = pd.concat([x for x in (_arm_rows(load_fidelity(root), "matrixgame", True), _arm_rows(b, "matrixgame", True)) if len(x)])
        g = g[g.workload.str.startswith(prefix)].drop_duplicates(["workload", "arm", "chunk"])
        for win in ("18-37", "38-60"):
            add(label, g, win)
    ref = s20.REF32
    late = pd.concat([load_fidelity(s20_runs), b])
    late = late[(late.model == "lingbot") & (late.ref_policy == ref) & (late.seed == 0) & (late.ref_seed == 0)
                & late.workload.str.startswith("rq2_loop") & late.policy.isin([s20.SPREAD, s20.SW17])]
    late = late.assign(arm=late.policy.map({s20.SPREAD: "w2", s20.SW17: "sw17"})).drop_duplicates(["workload", "arm", "chunk"])
    add("LingBot, loops, seed 0, against 1+32 (not full history)", late, "38-60")
    return pd.DataFrame(rows)


SDS = {"LingBot, 18-37, split pairs (stage 21)": 0.065, "LingBot, 28-37, split pairs": 0.087,
       "LingBot, 28-37, 1+2+14 - sink_window": 0.107, "0.065 x Matrix-Game's growth 18-37 to 38-60 (x1.9)": 0.12}
N_ROWS = 3                                 # decision rows of the plan; Holm's first step tests at 0.05 / 3


def t_quantile(p: float, df: int) -> float:
    """t with two-sided P(|T| > t) = p."""
    x = np.linspace(0, 8, 80001)
    return float(np.interp(1 - p, s21.t_cdf(x, df), x))


def mde_table() -> pd.DataFrame:
    """Smallest true mean detected with 80 / 90% (approximate: + 0.85 / 1.30 SE), last and first step of Holm over N_ROWS rows."""
    rows = []
    for src, sd in SDS.items():
        for n in (40, 20):
            se, last, first = sd / np.sqrt(n), r.T975[n - 1], t_quantile(0.05 / N_ROWS, n - 1)
            rows.append({"session_sd_from": src, "session_sd": sd, "sessions": n, "ci_half_width": last * se, "mde80_one_row": (last + 0.85) * se,
                         "mde80_holm_first": (first + 0.85) * se, "mde90_one_row": (last + 1.30) * se,
                         "max_mean_still_equivalent": max(s20.EQUIV - last * se, 0.0)})
    return pd.DataFrame(rows)


def power_table(draws: int = 20000) -> pd.DataFrame:
    """P(shown, right sign; at effect 0: either sign) of one decision row of 40 or 20 sessions, at Holm's last and first step."""
    rows = []
    for src, sd in SDS.items():
        for n in (40, 20):
            z = np.random.default_rng(0).normal(0, sd, (draws, n))
            last, first = r.T975[n - 1], t_quantile(0.05 / N_ROWS, n - 1)
            for eff in (0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
                x = z + eff
                t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n))
                t = np.abs(t) if eff == 0 else t
                rows.append({"session_sd_from": src, "session_sd": sd, "sessions": n, "effect": eff,
                             "p_shown_last_step": (t > last).mean(), "p_shown_first_step": (t > first).mean()})
    return pd.DataFrame(rows)


def cost_table(s: pd.DataFrame, s20_runs: Path) -> pd.DataFrame:
    full = s[s.run == "full61 (28 GPU chunks)"].s.sum()
    t = load_traces(s20_runs)
    arm = t[(t.model == "lingbot") & (t.seed == 0) & (t.policy == s20.SPREAD)].groupby("workload").t_chunk_ms.sum().mean() / 1e3
    sec = {"full": full, "sink_window 1+16": arm, "1+2+14": arm, "1+8+8": arm, "1+4+12": arm, "1+12+4": arm}
    h = {k: 40 * (v + OVERHEAD_S) / 3600 for k, v in sec.items()}
    rows = [{"what": f"{k}, 40 sessions, 61 chunks", "runs": 40, "s_of_chunks_per_run": v, "b200_h": h[k]} for k, v in sec.items()]
    plans = {"P1 (asked): full, sink_window, 1+2+14, 1+4+12, 1+8+8": [k for k in sec if k != "1+12+4"],
             "P2 (proposed): full, sink_window, 1+2+14, 1+8+8, 1+12+4": [k for k in sec if k != "1+4+12"],
             "P3: all five arms and full": list(sec), "P4: full, sink_window, 1+2+14": ["full", "sink_window 1+16", "1+2+14"]}
    rows += [{"what": k, "runs": 40 * len(v), "b200_h": sum(h[x] for x in v) + LOADS_H} for k, v in plans.items()]
    return pd.DataFrame(rows)


# ---- driver -------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path, twin_runs: str = "runs/rq3_lingbot_full61_g12", gate_runs: str = "runs/rq3_lingbot_stream_gate",
         s20_runs: str = "runs/rq3_lingbot17", s21_runs: str = "runs/rq3_lingbot17_split", loops_runs: str = "runs/rq3_retention",
         oab_runs: str = "runs/rq3_retention_oab", baseline_runs: str = "runs/rq2_sweep") -> list[Path]:
    runs, twin, gate, r20, r21, loops, oab, base = (r._abs(x) for x in (runs, twin_runs, gate_runs, s20_runs, s21_runs, loops_runs,
                                                                          oab_runs, baseline_runs))
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, name: str) -> None:
        if len(df):
            df.to_csv(out / name, index=False, float_format="%.4f")
            written.append(out / name)

    save(kept_table(), "kept.csv")
    save(scatter_table(r20, r21, loops, oab, base), "scatter.csv")
    save(mde_table(), "mde.csv")
    save(power_table(), "power.csv")
    rel = [str(p.parent.relative_to(runs)) for p in runs.rglob("DONE")] if runs.exists() else []
    if rel:
        s = session_table({"full61 (28 GPU chunks)": runs, "full61 (12 GPU chunks)": twin, "gate (4 GPU chunks)": gate,
                           "stage 20 (all on the GPU)": r20}, rel)
        save(s, "session.csv")
        save(checks(runs, twin, gate, r20), "checks.csv")
        save(cost_table(s, r20), "cost.csv")
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot61"))
    a = ap.parse_args()
    for p in make(a.root, a.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
