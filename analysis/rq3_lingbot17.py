"""RQ3 phase B stage 20: does the Matrix-Game spread rule carry to LingBot at budget 17?

    python analysis/rq3_lingbot17.py runs/rq3_lingbot17 --out figures/rq3_lingbot17
    python scripts/make_figures.py --only rq3_lingbot17

`coverage gap` per scene 1+2+14 (`spread`) against `sink_window` 1+16 (`sw17`): same 17 past chunks, same KV bytes. Outcome:
LPIPS to the LingBot `full` session of the same workload and seed, mean over chunks 18-37. Before chunk 18 both arms still
hold every past chunk (LPIPS 0, `checks.csv`); `full` OOMs at chunk 38 on a B200, so 37 is the last chunk with a true
full-history reference. (Every other phase B figure takes the 1+32 session as LingBot's reference; it evicts from chunk 34
on, so it isn't full history in the late window.)

Seeds. A seed is one noise tensor, the same in every scene of a set, so with a shared seed the seed effect is common to all
scenes and a CI over scenes omits it (stage 19). Here every scene has a seed of its own (`configs/experiments/
rq3_lingbot17.yaml`), so a t CI over the 40 (scene, seed) sessions covers the seed draw. Sets of sessions (`set`):
  own         40 scenes (20 loops, 20 out-and-back), each with its own seed: the decision set (the own-seed runs stop after
              chunk 37)
  own_loops / own_oab    its halves
  seed0       20 loops, the shared seed 0 (spread run here, the rest reused from `rq2_sweep`): reported, and compared with
              the same scenes' own seeds (`seeds.csv`)
  loops_mean  20 loops, mean of the two sessions

Rule (docs/results/rq3.md, stage 20; fixed before submitting). `own` contrast spread - sw17, t CI:
  - CI excludes 0: `shown` (its sign); else CI within +-0.03: `equivalent`; else |mean| >= 0.02 and >= 80% of sessions on the
    mean's side: `same direction, not shown`; else `no difference shown`.
  - verdict: shown < 0 -> the rule carries; shown > 0 -> recency beats the rule; equivalent -> no gain at 17; otherwise not told apart.
    `seeds disagree` if seed0 is shown in the other direction than `own` is; `(path-dependent)` if the loops and the
    out-and-back scenes are shown in opposite directions; `gate failed` if checks.csv isn't all 0.

Files: power.csv (pre-run: probability of `shown`, from existing runs and the shared-seed share seen at stage 19), and once the
runs are scored: contrast.csv, levels.csv, seeds.csv, late.csv (seed 0, chunks 45-60, against the 1+32 session), checks.csv,
cost.csv, scene_values.csv, verdict.csv, lingbot17.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_fidelity, load_traces
from style import TEXT, TEXT_2

import rq3_retention as r

SW17, SPREAD, FULL = "sink_window-sink1-window16", "coverage-k14-per_sceneTrue-sink1-spreadgap-window2", "full"
REF32 = r.REF_POLICY["lingbot"]                         # sink_window 1+32
KINDS = {SW17: "sw17", SPREAD: "spread"}
FIRST, LAST = 18, 37                                    # decision window
WINDOWS = {"18-37": (18, 37), "18-27": (18, 27), "28-37": (28, 37)}
EQUIV, MIN_MEAN, SIDE = 0.03, 0.02, 0.8                 # reading thresholds
LATE = (45, 60)
BUDGETS = {f"sink_window-sink1-window{w}": w + 1 for w in (2, 4, 8, 16, 32)}
N_SEEDS_SCENES = (20, 40)


def short(w: str) -> str:
    return "loops" if w.startswith("rq2_loop") else "oab"


# ---- loading ------------------------------------------------------------------------------------------------------------

def load(runs: Path, base: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LingBot fidelity rows of `runs` and of `rq2_sweep` (clean)."""
    out = []
    for root in (runs, base):
        f = load_fidelity(root) if root.exists() else pd.DataFrame()
        f = f[(f.model == "lingbot") & (f["mode"] == "clean")] if len(f) else f
        out.append(f.assign(ref_exp=f.ref.str.split("/").str[0]) if len(f) else f)
    return out[0], out[1]


def curves(new: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """(set in {own, seed0}, workload, seed, kind, chunk, lpips) of the two arms against `full` of the same seed."""
    parts = []
    cols = ["workload", "seed", "chunk", "lpips", "policy"]
    if len(new):    # own seeds: `full` of the same runs; seed 0: rq2_sweep's `full` (the repeated seed-0 sessions stay out)
        n = new[(new.ref_policy == FULL) & (new.ref_seed == new.seed) & new.policy.isin(KINDS)]
        parts.append(n[(n.seed != 0) & (n.ref_exp != "rq2_sweep")][cols].assign(set="own"))
        parts.append(n[(n.seed == 0) & (n.policy == SPREAD) & (n.ref_exp == "rq2_sweep")][cols].assign(set="seed0"))
    if len(base):
        b = base[(base.ref_policy == FULL) & (base.ref_seed == 0) & (base.seed == 0) & (base.policy == SW17)
                 & base.workload.str.startswith("rq2_loop")]
        parts.append(b[cols].assign(set="seed0"))
    f = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*cols, "set"])
    f["kind"] = f.policy.map(KINDS)
    return f.drop(columns="policy")


def sessions(f: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Per session (set, workload, seed) the mean LPIPS of both arms over the window, sessions with both arms only, over
    the chunks every session of the same set has."""
    g = f[(f.chunk >= first) & (f.chunk <= last)]
    if g.empty:
        return pd.DataFrame(columns=["set", "workload", "seed", "sw17", "spread", "d"])
    out = []
    for s, d in g.groupby("set"):
        d = d[d.groupby("chunk").workload.transform("nunique") == d.workload.nunique()]
        t = d.pivot_table(index=["workload", "seed"], columns="kind", values="lpips").reset_index()
        out.append(t.assign(set=s))
    t = pd.concat(out, ignore_index=True)
    for k in ("sw17", "spread"):
        if k not in t:
            t[k] = np.nan
    t = t.dropna(subset=["sw17", "spread"])
    return t.assign(d=t.spread - t.sw17)


def loops_mean(t: pd.DataFrame) -> pd.DataFrame:
    """Per loop the mean of its own-seed and its seed-0 session (loops with both)."""
    g = t[t.workload.str.startswith("rq2_loop") & t["set"].isin(["own", "seed0"])]
    m = g.groupby("workload").agg(sw17=("sw17", "mean"), spread=("spread", "mean"), d=("d", "mean"), n=("d", "size"))
    return m[m.n == 2].reset_index().assign(set="loops_mean")


def rows_of(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The sets of sessions reported, from the session table."""
    own = t[t["set"] == "own"]
    out = {"own": own, "own_loops": own[own.workload.map(short) == "loops"], "own_oab": own[own.workload.map(short) == "oab"],
           "seed0": t[t["set"] == "seed0"], "loops_mean": loops_mean(t)}
    return {k: v for k, v in out.items() if len(v) >= 2}


# ---- rule ---------------------------------------------------------------------------------------------------------------

def reading(x: np.ndarray) -> tuple[str, float, float]:
    """(reading, ci_lo, ci_hi) of paired differences x: shown < 0 / shown > 0 / equivalent / same direction / none."""
    x = np.asarray(x, float)
    lo, hi = r.t_ci(x)
    m = x.mean()
    side = (np.sign(x) == np.sign(m)).mean()
    if hi < 0:
        return "shown < 0", lo, hi
    if lo > 0:
        return "shown > 0", lo, hi
    if -EQUIV <= lo and hi <= EQUIV:
        return "equivalent", lo, hi
    if abs(m) >= MIN_MEAN and side >= SIDE:
        return "same direction, not shown", lo, hi
    return "no difference shown", lo, hi


def verdict(own: str, seed0: str | None, halves: tuple = (), gates_ok: bool = True) -> str:
    """The verdict of the decision set: `own` reading, `seed0` reading, the loops / out-and-back readings (`halves`)."""
    if not gates_ok:
        return "gate failed"
    opposite = {"shown < 0", "shown > 0"}
    if seed0 and {own, seed0} == opposite:
        return "seeds disagree"
    v = {"shown < 0": "the rule carries", "shown > 0": "recency beats the rule", "equivalent": "no gain at 17"}.get(
        own, "not told apart")
    return f"{v} (path-dependent)" if set(halves) == opposite else v


def contrast_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in WINDOWS.items():
        for s, t in rows_of(sessions(f, a, b)).items():
            read, lo, hi = reading(t.d.values)
            rows.append({"window": name, "set": s, "sessions": len(t), "sw17": t.sw17.mean(), "spread": t.spread.mean(),
                         "diff_mean": t.d.mean(), "ci_lo": lo, "ci_hi": hi, "sd": t.d.std(ddof=1),
                         "spread_closer": int((t.d < 0).sum()), "reading": read})
    return pd.DataFrame(rows)


def seed_effect(f: pd.DataFrame) -> pd.DataFrame:
    """The loops' contrast with their own seed minus with the shared seed 0 (paired over scenes), and the split of one session's
    scatter into seed noise and scene effect."""
    rows = []
    for name, (a, b) in WINDOWS.items():
        t = sessions(f, a, b)
        p = t[t.workload.str.startswith("rq2_loop")].pivot_table(index="workload", columns="set", values="d").dropna()
        if {"own", "seed0"} <= set(p.columns) and len(p) >= 2:
            s = p.own - p.seed0
            x = p[["own", "seed0"]]
            noise = float(x.var(axis=1, ddof=1).mean())
            scene = max(float(x.mean(axis=1).var(ddof=1)) - noise / 2, 0.0)
            lo, hi = r.t_ci(s.values)
            rows.append({"window": name, "scenes": len(p), "diff_own": p.own.mean(), "diff_seed0": p.seed0.mean(),
                         "shift_mean": s.mean(), "ci_lo": lo, "ci_hi": hi, "shift_se": s.std(ddof=1) / np.sqrt(len(s)),
                         "noise_sd": np.sqrt(noise), "scene_sd": np.sqrt(scene),
                         "noise_share": noise / (noise + scene) if noise + scene else np.nan})
    return pd.DataFrame(rows)


def late_table(new: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Seed 0, loops, chunks 45-60 against the 1+32 session (which isn't full history there): reported only."""
    if new.empty or base.empty:
        return pd.DataFrame()
    pick = lambda f, pol: f[(f.policy == pol) & (f.ref_policy == REF32) & (f.seed == 0) & (f.ref_seed == 0)
                            & f.workload.str.startswith("rq2_loop") & f.chunk.between(*LATE)]
    s, w = (pick(f, p).groupby("workload").lpips.mean() for f, p in ((new, SPREAD), (base, SW17)))
    x = (s - w).dropna()
    if len(x) < 2:
        return pd.DataFrame()
    read, lo, hi = reading(x.values)
    return pd.DataFrame([{"chunks": f"{LATE[0]}-{LATE[1]}", "ref": REF32, "scenes": len(x), "spread": s.mean(), "sw17": w.mean(),
                          "diff_mean": x.mean(), "ci_lo": lo, "ci_hi": hi, "spread_closer": int((x < 0).sum()), "reading": read}])


def levels_table(new: pd.DataFrame, base: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Levels over 18-37: the seed-0 loops' `sink_window` curve and spread (with the equivalent `sink_window` budget), and the
    own-seed means; `seed_spread` = own-seed `full` against seed-0 `full` on the loops."""
    rows = []
    win = lambda g: g[g.chunk.between(FIRST, LAST)]
    if len(base):
        b = win(base[(base.ref_policy == FULL) & (base.ref_seed == 0) & (base.seed == 0) & base.policy.isin(BUDGETS)
                     & base.workload.str.startswith("rq2_loop")])
        for pol, g in b.groupby("policy"):
            y = g.groupby("workload").lpips.mean()
            rows.append({"set": "seed0", "kind": "sink_window", "budget": BUDGETS[pol], "sessions": len(y), "lpips_mean": y.mean()})
    for s, t in rows_of(sessions(f, FIRST, LAST)).items():
        for k in ("sw17", "spread"):
            rows.append({"set": s, "kind": k, "budget": 17, "sessions": len(t), "lpips_mean": t[k].mean()})
    out = pd.DataFrame(rows)
    out["equiv_budget"] = np.nan
    sw = out[(out["set"] == "seed0") & (out.kind == "sink_window")].sort_values("budget")
    if len(sw) >= 2 and (np.diff(sw.lpips_mean) < 0).all():
        i = (out["set"] == "seed0") & (out.kind == "spread")
        y = out.lpips_mean[i]
        out.loc[i, "equiv_budget"] = 2 ** np.interp(-y, -sw.lpips_mean.values, np.log2(sw.budget.values))
    if len(new):
        c = win(new[(new.policy == FULL) & (new.ref_policy == FULL) & (new.seed != 0) & (new.ref_seed == 0)
                    & (new.ref_exp == "rq2_sweep") & new.workload.str.startswith("rq2_loop")])
        if len(c):
            y = c.groupby("workload").lpips.mean()
            out = pd.concat([out, pd.DataFrame([{"set": "own_loops", "kind": "seed_spread", "budget": np.nan, "sessions": len(y),
                                                 "lpips_mean": y.mean()}])], ignore_index=True)
    return out


def checks(new: pd.DataFrame, base: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Gates: both arms equal `full` before the first eviction (chunk <= 17); the repeated seed-0 sessions reproduce rq2_sweep's
    per-chunk LPIPS to `full` exactly."""
    rows = [{"check": "max LPIPS to full, chunks <= 17", "n": len(g), "value": g.lpips.max()}
            for _, g in f[f.chunk <= 17].groupby("kind")]
    if len(new):
        rep = new[(new.seed == 0) & (new.policy == SW17) & (new.ref_policy == FULL) & (new.ref_seed == 0)
                  & (new.ref_exp == "rq2_sweep")]
        b = base[(base.seed == 0) & (base.policy == SW17) & (base.ref_policy == FULL) & (base.ref_seed == 0)]
        m = rep.merge(b, on=["workload", "chunk"], suffixes=("", "_base"))
        if len(m):
            rows.append({"check": "max |LPIPS - rq2_sweep's|, repeated sw17, seed 0", "n": len(m),
                         "value": (m.lpips - m.lpips_base).abs().max()})
        rf = new[(new.seed == 0) & (new.policy == FULL) & (new.ref_policy == FULL) & (new.ref_exp == "rq2_sweep")]
        if len(rf):
            rows.append({"check": "max LPIPS to rq2_sweep's, repeated full, seed 0", "n": len(rf), "value": rf.lpips.max()})
    return pd.DataFrame(rows)


def cost_table(runs: Path, base: Path) -> pd.DataFrame:
    """KV bytes, peak memory, chunk time of the arms (own-seed runs, chunks 2-37) and sw17 of rq2_sweep."""
    rows = []
    t = load_traces(runs) if runs.exists() else pd.DataFrame()
    if len(t):
        t = t[(t.model == "lingbot") & (t.seed != 0) & t.policy.isin([SW17, SPREAD, FULL])]
        for pol, g in t.groupby("policy"):
            g2 = g[g.chunk_idx >= 2]
            rows.append({"policy": pol, "runs": g.groupby(["workload", "seed"]).ngroups,
                         "kv_gib_last": g[g.chunk_idx == g.chunk_idx.max()].kv_bytes.mean() / style.GIB,
                         "peak_gib_max": g.mem_peak_bytes.max() / style.GIB, "chunk_ms_median": g2.t_chunk_ms.median(),
                         "chunk_ms_last10": g[g.chunk_idx >= 28].t_chunk_ms.median()})
    return pd.DataFrame(rows)


# ---- power --------------------------------------------------------------------------------------------------------------

def p_shown(effect: float, n: int, scene_sd: float, seed_sd: float, noise_sd: float, shared: bool, draws: int = 20000,
            rng_seed: int = 0) -> tuple[float, float]:
    """(P(CI excludes 0 with the true sign), P(it excludes 0 with the other sign)) for a t CI over n sessions with true mean
    `effect`: each session = effect + scene effect + noise, plus a seed effect, common to all sessions if `shared`, else
    each session's own."""
    rng = np.random.default_rng(rng_seed)
    x = effect + rng.normal(0, 1, (draws, n)) * np.hypot(scene_sd, noise_sd)
    x = x + (rng.normal(0, seed_sd, (draws, 1)) if shared else rng.normal(0, seed_sd, (draws, n)))
    m, h = x.mean(1), r.T975[n - 1] * x.std(1, ddof=1) / np.sqrt(n)
    sign = -1.0 if effect <= 0 else 1.0
    return float(((np.sign(m) == sign) & (np.abs(m) > h)).mean()), float(((np.sign(m) == -sign) & (np.abs(m) > h)).mean())


def power_table(base: pd.DataFrame) -> pd.DataFrame:
    """Probability of `shown` for true effects -0.00 .. -0.08, per design. The scatter of one session is unknown for this
    contrast; two proxies: LingBot's own `sw17 - sw9` (18-37, seed 0: pessimistic, a bigger contrast) and Matrix-Game's
    1+4+12 - sw17 (18-37, 0.031). Seed sd: 0.036 = stage 19's one observed shift (0.051 / sqrt 2); 0 and 0.015 also."""
    b = base[(base.ref_policy == FULL) & (base.ref_seed == 0) & (base.seed == 0) & base.workload.str.startswith("rq2_loop")
             & base.chunk.between(FIRST, LAST)]
    p = b.groupby(["workload", "policy"]).lpips.mean().unstack("policy")
    ling = float((p[SW17] - p["sink_window-sink1-window8"]).std(ddof=1))
    rows = []
    designs = {"shared seed, 20 loops": (20, True), "own seeds, 20 scenes": (20, False), "own seeds, 40 scenes": (40, False)}
    for sd_from, sd in (("LingBot sw17 - sw9", ling), ("Matrix-Game 1+4+12 - sw17", 0.031)):
        for seed_sd in (0.0, 0.015, 0.036):
            for name, (n, shared) in designs.items():
                for eff in (0.0, -0.02, -0.03, -0.05, -0.08):
                    ok, wrong = p_shown(eff, n, sd, seed_sd, 0.0, shared)
                    rows.append({"design": name, "session_sd_from": sd_from, "session_sd": sd, "seed_sd": seed_sd, "effect": eff,
                                 "p_shown": ok if eff else ok + wrong, "p_wrong_sign": wrong if eff else np.nan})
    return pd.DataFrame(rows)


# ---- figure -------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, out: Path) -> Path:
    """Left: spread - sw17 per chunk (sets). Right: the contrast per set, 18-37, with the reading thresholds."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.0), squeeze=False)
    colors = {"own": TEXT, "own_loops": style.SERIES[0], "own_oab": style.SERIES[1], "seed0": style.SERIES[2]}
    names = {"own": "own seeds, 40 scenes (decides)", "own_loops": "own seeds, loops", "own_oab": "own seeds, out-and-back",
             "seed0": "shared seed 0, loops", "loops_mean": "loops, both seeds"}
    ax = axes[0, 0]
    style.panel_title(ax, "LingBot, budget 17: 1+2+14 - sink_window 1+16, per chunk")
    for s, t in rows_of(sessions(f, FIRST, LAST)).items():
        if s not in colors:
            continue
        g = f[f["set"] == ("own" if s.startswith("own") else "seed0")]
        if s != "own":
            g = g[g.workload.map(short).eq({"own_loops": "loops", "own_oab": "oab", "seed0": "loops"}[s])]
        d = g.pivot_table(index=["chunk", "workload", "seed"], columns="kind", values="lpips").dropna()
        d = (d.spread - d.sw17).groupby("chunk").agg(["mean", "count", "std"])
        d = d[(d.index >= FIRST - 2) & (d.index <= LAST)]    # later chunks: only the scenes whose `full` got that far
        ax.plot(d.index, d["mean"], color=colors[s], linewidth=2 if s == "own" else 1.4, linestyle="-" if s == "own" else (0, (4, 2)))
        if s == "own":
            h = 2.02 * d["std"] / np.sqrt(d["count"])
            ax.fill_between(d.index, d["mean"] - h, d["mean"] + h, color=colors[s], alpha=0.12, linewidth=0)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    for c in (FIRST, LAST + 1):
        ax.axvline(c - 0.5, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
    ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS to `full` (negative = spread closer)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    style.panel_title(ax, f"Mean over chunks {FIRST}-{LAST}, 95% t CI")
    c = con[con.window == f"{FIRST}-{LAST}"]
    y = np.arange(len(c))[::-1]
    for yi, (_, row) in zip(y, c.iterrows()):
        ax.errorbar(row.diff_mean, yi, xerr=[[row.diff_mean - row.ci_lo], [row.ci_hi - row.diff_mean]], fmt="o",
                    color=colors.get(row.set, TEXT_2), capsize=4, markersize=7)
        ax.annotate(f"{row.reading} ({row.spread_closer}/{row.sessions} closer)", (row.diff_mean, yi), xytext=(0, 9),
                    textcoords="offset points", fontsize=8, color=TEXT_2, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([names.get(s, s) for s in c.set], fontsize=8)
    ax.set_ylim(-0.6, len(c) - 0.4)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-EQUIV, EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_xlabel("Δ LPIPS (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[s], linewidth=2) for s in colors]
    return style.finish(fig, "RQ3 phase B · stage 20: spread rule vs sink_window at 17, LingBot (reference: `full`, same seed)",
                        handles, [names[s] for s in colors], out, ncol=2)


# ---- driver -------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path, baseline_runs: str = "runs/rq2_sweep") -> list[Path]:
    runs, base_root = r._abs(runs), r._abs(baseline_runs)
    new, base = load(runs, base_root)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, name: str) -> None:
        if len(df):
            df.to_csv(out / name, index=False, float_format="%.4f")
            written.append(out / name)

    if len(base[(base.ref_policy == FULL)]) if len(base) else 0:
        save(power_table(base), "power.csv")
    f = curves(new, base)
    t = sessions(f, FIRST, LAST) if len(f) else pd.DataFrame()
    if len(t) == 0 or (t["set"] == "own").sum() < 2:
        return written                          # pre-run: power.csv only
    con = contrast_table(f)
    main = con[con.window == f"{FIRST}-{LAST}"].set_index("set")
    ck = checks(new, base, f)
    halves = (main.reading.get("own_loops"), main.reading.get("own_oab"))
    v = pd.DataFrame([{"reading_own": main.reading["own"], "reading_seed0": main.reading.get("seed0"), "reading_own_loops": halves[0],
                       "reading_own_oab": halves[1], "gates_ok": bool((ck.value <= 1e-9).all()),
                       "verdict": verdict(main.reading["own"], main.reading.get("seed0"), halves, bool((ck.value <= 1e-9).all()))}])
    save(con, "contrast.csv")
    save(levels_table(new, base, f), "levels.csv")
    save(seed_effect(f), "seeds.csv")
    save(late_table(new, base), "late.csv")
    save(ck, "checks.csv")
    save(cost_table(runs, base_root), "cost.csv")
    save(v, "verdict.csv")
    save(t.assign(shape=t.workload.map(short)).sort_values(["set", "workload", "seed"]), "scene_values.csv")
    written.append(plot(f, con, out / "lingbot17.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot17"))
    ap.add_argument("--baseline-runs", default="runs/rq2_sweep")
    a = ap.parse_args()
    for p in make(a.root, a.out, baseline_runs=a.baseline_runs):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
