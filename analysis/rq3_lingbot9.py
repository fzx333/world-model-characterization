"""RQ3 phase B stage 24: LingBot at budget 9, against the 61-chunk `full` of stage 23.

    python analysis/rq3_lingbot9.py runs/rq3_lingbot9 --out figures/rq3_lingbot9
    python scripts/make_figures.py --only rq3_lingbot9

Four arms with the same 9 past chunks on stage 23's 40 (scene, own seed) sessions: `sink_window` 1+8 and `coverage gap` per scene
1+2+6, 1+4+4, 1+6+2. Outcome: LPIPS to the same-seed `full` (runs/rq3_lingbot61), mean per session over the decision windows
E = 10-29 (the 20 chunks from the first eviction, as 18-37 at 17) and L = 38-60 (stage 23's), t CI over the 40 sessions.

Rule (docs/results/rq3.md, stage 24; fixed before submitting). Reading per row as stage 21 (`rq3_lingbot17_split.reading`).
  rule family (Holm over 2): D1 = 1+2+6 - sink_window in E and in L.
  split family (Holm over 4): D2 = 1+6+2 - 1+2+6 and D3 = 1+4+4 - 1+2+6, each in E and in L.
  `rule_verdict` from D1, `split_verdict` per window from D2 and D3. `(path-dependent)`: a row shown in opposite directions on the loops
  and the out-and-back scenes. `(no room)`: a row of a window not shown while the loops' 1+2+6 level is >= 0.9 of their cross-seed
  distance there. `gate failed` if a row of checks.csv is off.

Files, pre-run (no run needed): kept.csv, sd.csv, mde.csv, power.csv. Once the runs are scored: contrast.csv, levels.csv, ceiling.csv,
checks.csv, cost.csv, scene_values.csv, verdict.csv, lingbot9.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rq3_lingbot17 as s20
import rq3_lingbot17_split as s21
import rq3_lingbot61_sweep as s23
import rq3_retention as r
import style
from load import load_fidelity, load_traces
from style import TEXT_2

from simulate_kept import simulate  # s21 put scripts/rq3 on the path

FULL, N, CHUNKS = s20.FULL, 40, 61
WINDOW_OF = {"w2": 2, "w4": 4, "w6": 6}
CFG = {**{a: {"name": "coverage", "sink": 1, "window": w, "k": 8 - w, "spread": "gap", "per_scene": True} for a, w in WINDOW_OF.items()},
       "sw9": {"name": "sink_window", "sink": 1, "window": 8}}
LABELS = {**{a: f"1+{w}+{8 - w}" for a, w in WINDOW_OF.items()}, "sw9": "sink_window 1+8"}
TAGS = {**{a: f"coverage-k{8 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for a, w in WINDOW_OF.items()}, "sw9": "sink_window-sink1-window8"}
ARMS = tuple(CFG)
WINDOWS = {"E": (10, 29), "L": (38, 60), "10-37": (10, 37), "30-37": (30, 37), "20-32": (20, 32), "49-60": (49, 60)}
DECISION_WINDOWS = ("E", "L")
D1, D2, D3 = ("w2", "sw9"), ("w6", "w2"), ("w4", "w2")
CONTRASTS = {"D1": D1, "D2": D2, "D3": D3}
REPORTED = [("w6", "w4"), ("w4", "sw9"), ("w6", "sw9")]
REGRESSION = {"rq2_loop_5": 0, "rq2_loop_72": 0}                    # sink_window 1+8, seed 0 = rq2_sweep
NO_ROOM = 0.9
REF_EXP = "rq3_lingbot61"


def name(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


# ---- pre-run ------------------------------------------------------------------------------------------------------------

def kept_table() -> pd.DataFrame:
    seeds = s21.seeds_map()
    hist = {a: {w: simulate(cfg, w, s, CHUNKS) for w, s in seeds.items()} for a, cfg in CFG.items()}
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
            rows.append({"window": win, "chunks": f"{lo}-{hi}", "arm": LABELS[a], "dist_to_kept_mean": np.mean(dist),
                         "dist_lo": min(scene), "dist_hi": max(scene), "farthest_past_chunk_mean": np.mean(hole),
                         "contiguous_recent_mean": np.mean(run), "kept_shared_with_1+2+6": np.mean(share),
                         "distinct_sets_at_end": len({tuple(x[hi]) for x in h.values()})})
    return pd.DataFrame(rows)


def sd_table() -> pd.DataFrame:
    """Session SDs for power: stage 23's contrasts and, from rq2_sweep's seed-0 loops and out-and-back scenes, sw9 - sw17 (a
    contrast with a budget-9 arm)."""
    c = pd.read_csv(r._abs("figures/rq3_lingbot61_sweep/contrast.csv"))
    rows = [{"source": "stage 23, 40 sessions", "window": x.window, "contrast": x.contrast, "sd": x.sd}
            for x in c[(c["set"] == "own") & c.window.isin(("18-37", "38-60"))
                       & c.contrast.isin(("1+2+14 - sink_window 1+16", "1+12+4 - 1+2+14", "1+8+8 - 1+2+14"))].itertuples()]
    f = load_fidelity(r._abs("runs/rq2_sweep"))
    g = f[(f.model == "lingbot") & (f["mode"] == "clean") & (f.seed == 0) & (f.ref_policy == FULL)
          & f.workload.str.startswith(("rq2_loop", "rq2_oab"))]
    for win, (lo, hi) in (("10-29", (10, 29)), ("10-37", (10, 37)), ("18-37", (18, 37))):
        t = g[g.chunk.between(lo, hi)].pivot_table(index="workload", columns="policy", values="lpips")
        rows.append({"source": "rq2_sweep, 25 seed-0 scenes", "window": win, "contrast": "sink_window 9 - sink_window 17",
                     "sd": float((t["sink_window-sink1-window8"] - t["sink_window-sink1-window16"]).dropna().std())})
    return pd.DataFrame(rows)


def t_quantile(p: float, df: int) -> float:
    x = np.linspace(0, 8, 80001)
    return float(np.interp(1 - p, s21.t_cdf(x, df), x))


POWER_SDS = {"stage 23, D1 38-60": 0.062, "stage 23, D1 18-37": 0.077, "stage 23, D2 38-60": 0.067, "stage 23, D2 18-37": 0.078,
             "stage 23, D3 38-60": 0.048, "stage 23, D3 18-37": 0.064, "sw9 - sw17, 10-29, seed 0": 0.050}


def mde_table() -> pd.DataFrame:
    """Smallest true mean detected with 80% at 40 sessions: Holm's last step (one row) and first step over 2 (D1) or 4 (D2, D3) rows."""
    rows = []
    for src, sd in POWER_SDS.items():
        se = sd / np.sqrt(N)
        rows.append({"session_sd_from": src, "session_sd": sd, "ci_half_width": r.T975[N - 1] * se,
                     **{f"mde80_{k}": (q + 0.85) * se for k, q in (("one_row", r.T975[N - 1]), ("first_of_2", t_quantile(0.025, N - 1)),
                                                                   ("first_of_4", t_quantile(0.0125, N - 1)))},
                     "max_mean_still_equivalent": max(s20.EQUIV - r.T975[N - 1] * se, 0.0)})
    return pd.DataFrame(rows)


def power_table(draws: int = 20000) -> pd.DataFrame:
    """P(shown, right sign) of one decision row of 40 sessions: at Holm's last step, and at the first step over 2 or 4 rows (the
    worst case: the others must be smaller)."""
    rows = []
    for src, sd in POWER_SDS.items():
        z = np.random.default_rng(0).normal(0, sd, (draws, N))
        crit = {"one_row": r.T975[N - 1], "first_of_2": t_quantile(0.025, N - 1), "first_of_4": t_quantile(0.0125, N - 1)}
        for eff in (0.0, 0.015, 0.02, 0.03, 0.04, 0.06):
            x = z + eff
            t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(N))
            rows.append({"session_sd_from": src, "session_sd": sd, "effect": eff,
                         **{f"p_{k}": (np.abs(t) > q).mean() if eff == 0 else (t > q).mean() for k, q in crit.items()}})
    return pd.DataFrame(rows)


# ---- loading ------------------------------------------------------------------------------------------------------------

def curves(f: pd.DataFrame) -> pd.DataFrame:
    """(workload, seed, chunk, lpips, arm): the own-seed sessions (seed != 0) against the same-seed `full` of REF_EXP."""
    if f.empty:
        return pd.DataFrame(columns=["workload", "seed", "chunk", "lpips", "arm"])
    tag = {v: k for k, v in TAGS.items()}
    g = f[(f.model == "lingbot") & (f["mode"] == "clean") & (f.ref_policy == FULL) & (f.ref_seed == f.seed) & (f.seed != 0)
          & (f.ref.str.split("/").str[0] == REF_EXP) & f.policy.isin(tag)]
    return g.assign(arm=g.policy.map(tag))[["workload", "seed", "chunk", "lpips", "arm"]]


def sessions(f: pd.DataFrame, win: str) -> pd.DataFrame:
    return s21.sessions(f, *WINDOWS[win], ARMS)


# ---- rule ---------------------------------------------------------------------------------------------------------------

def contrast_table(f: pd.DataFrame) -> pd.DataFrame:
    """All contrasts over every window and set; the decision rows (own set; D1 x E, L with Holm over 2; D2, D3 x E, L with Holm
    over 4) carry the adjusted p."""
    tables = {(win, s): t for win in WINDOWS for s, t in s21.halves(sessions(f, win)).items()}
    p_own = {(d, win): s21.t_p((tables[win, "own"][a] - tables[win, "own"][b]).values)
             for d, (a, b) in CONTRASTS.items() for win in DECISION_WINDOWS if (win, "own") in tables}
    adj = {}
    for fam in (("D1",), ("D2", "D3")):
        keys = [(d, w) for d in fam for w in DECISION_WINDOWS]
        adj.update(zip(keys, s21.holm([p_own[k] for k in keys])))
    rows = []
    for (win, s), t in tables.items():
        for d, (a, b) in list(CONTRASTS.items()) + [(None, x) for x in REPORTED]:
            diff = (t[a] - t[b]).dropna()
            decides = s == "own" and d is not None and (d, win) in adj
            pr = adj[d, win] if decides else s21.t_p(diff.values)
            read, lo, hi = s21.reading(diff.values, pr)
            rows.append({"window": win, "set": s, "row": d or "reported", "contrast": name(a, b), "decides": decides, "sessions": len(diff),
                         "diff_mean": diff.mean(), "ci_lo": lo, "ci_hi": hi, "sd": diff.std(ddof=1), "p": s21.t_p(diff.values),
                         "p_holm": adj[d, win] if decides else np.nan, "first_closer": int((diff < 0).sum()), "median": diff.median(),
                         "reading": read})
    return pd.DataFrame(rows)


def _path(half: tuple) -> str:
    return " (path-dependent)" if set(half) == {"shown < 0", "shown > 0"} else ""


def rule_verdict(reads: dict[str, str], halves: dict[str, tuple] = {}, no_room: set = frozenset()) -> str:
    """D1 over the windows E and L: {'E': reading, 'L': reading}."""
    e, l = reads["E"], reads["L"]
    if "shown > 0" in (e, l):
        out = "recency wins in " + " and ".join(w for w in DECISION_WINDOWS if reads[w] == "shown > 0")
    elif e == l == "shown < 0":
        out = "the spread rule beats sink_window at 9, early and late"
    elif e == "shown < 0":
        out = "the spread rule beats sink_window at 9 early (10-29), not shown late"
    elif l == "shown < 0":
        out = "the spread rule beats sink_window at 9 late (38-60), not shown early"
    elif e == l == "equivalent":
        out = "no gain at 9"
    else:
        out = "not told apart"
    if no_room:
        out += " (no room in " + ", ".join(sorted(no_room)) + ")"
    return out + "".join(_path(h) for h in halves.values())


def split_verdict(d2: str, d3: str, half2: tuple = (), half3: tuple = (), no_room: bool = False) -> str:
    """D2 = 1+6+2 - 1+2+6 and D3 = 1+4+4 - 1+2+6 of one window."""
    if "shown < 0" in (d2, d3):
        out = "a longer recent window helps: " + ", ".join(n for n, x in (("1+6+2", d2), ("1+4+4", d3)) if x == "shown < 0")
    elif d2 == d3 == "shown > 0":
        out = "the recent window matters, already at 4 (spread slots help)"
    elif d2 == "shown > 0":
        out = "the recent window matters between 4 and 6"
    elif d3 == "shown > 0":
        out = "inconsistent, no window claim"
    elif d2 == d3 == "equivalent":
        out = "the window doesn't matter (2-6)"
    else:
        out = "not told apart"
    if no_room and not all(x.startswith("shown") for x in (d2, d3)):
        out += " (no room)"
    return out + (_path(half2) or _path(half3))


# ---- ceiling --------------------------------------------------------------------------------------------------------------

def ceiling_table(f: pd.DataFrame) -> pd.DataFrame:
    """Cross-seed distance of `full` in the window (loops, 20 scenes) and the loops' 1+2+6 level as a share of it. E: own-seed `full` (rq3_lingbot17)
    against the seed-0 `full` (both exact, chunks 0-37); L: stage 23's stand-ins (they truncate), the smaller."""
    rows = []
    g17 = load_fidelity(r._abs("runs/rq3_lingbot17"))
    e = g17[(g17.policy == FULL) & (g17.ref_policy == FULL) & (g17.ref_seed == 0) & (g17.seed != 0) & g17.workload.str.startswith("rq2_loop")
            & g17.chunk.between(*WINDOWS["E"])] if len(g17) else g17
    if len(e):
        rows.append(("E", "full, seed 0 vs own seed (20 loops)", e.groupby("workload").lpips.mean().mean()))
    g61 = load_fidelity(r._abs("runs/rq3_lingbot61"))
    for pol, label in ((s23.TAGS["w2"], "stage 23 1+2+14, seed 0"), (s20.REF32, "1+32, seed 0")):
        x = g61[(g61.policy == FULL) & (g61.seed != 0) & (g61.ref_seed == 0) & (g61.ref_policy == pol) & g61.workload.str.startswith("rq2_loop")
                & g61.chunk.between(*WINDOWS["L"])] if len(g61) else g61
        if len(x):
            rows.append(("L", label, x.groupby("workload").lpips.mean().mean()))
    t = {w: sessions(f, w) for w in DECISION_WINDOWS}
    out = []
    for win, label, cs in rows:
        lv = t[win][t[win].workload.map(s20.short) == "loops"].w2.mean() if len(t[win]) else np.nan
        out.append({"window": win, "against": label, "cross_seed_lpips": cs, "loops_1+2+6_level": lv, "level_over_cross_seed": lv / cs})
    return pd.DataFrame(out)


# ---- gates ----------------------------------------------------------------------------------------------------------------

def kept_mismatch(t: pd.DataFrame, arm: str, seeds: dict[str, int]) -> tuple[int, int]:
    g, bad, n = t[t.policy == TAGS[arm]], 0, 0
    for (wl, seed), s in g.groupby(["workload", "seed"]):
        if seed == 0:
            continue                         # the regression sessions
        if seeds.get(wl) != seed:
            bad += 1
            continue
        sim = simulate(CFG[arm], wl, int(seed), int(s.chunk_idx.max()) + 1)
        bad += sum(list(x) != sim[int(c)] for c, x in zip(s.chunk_idx, s.ctx_chunks))
        n += 1
    return n, bad


def checks(f: pd.DataFrame, runs: Path) -> pd.DataFrame:
    """Gates: `value` must be <= `limit`, `n` == `n_expected`."""
    rows, seeds, root = [], s21.seeds_map(), runs.parent

    def add(check, n, n_expected, value, limit=0.0):
        rows.append({"check": check, "n": n, "n_expected": n_expected, "value": value, "limit": limit, "ok": bool(n == n_expected and value <= limit)})

    done = sorted(p.parent for p in runs.rglob("DONE"))
    states = [json.loads((d / "status.json").read_text()) for d in done]
    n_runs = 4 * N + len(REGRESSION)
    add("runs complete, 61 chunks", len(done), n_runs, sum(s["status"] != "complete" or s["chunks_completed"] != CHUNKS for s in states))
    tr = load_traces(runs)
    for a in ARMS:
        files = differ = 0
        for d in sorted((runs / "lingbot").glob(f"*/{TAGS[a]}/clean-seed*")):
            if d.name.endswith("seed0"):
                continue
            n, x = s23._identical(d, root / REF_EXP / "lingbot" / d.parent.parent.name / FULL / d.name, 9)
            files, differ = files + n, differ + x
        add(f"keyframes of chunks 0-9 differing from rq3_lingbot61's full, {LABELS[a]}", files, N * 10, differ)
    for a in ARMS:
        g = f[(f.arm == a) & (f.chunk <= 9)]
        add(f"max LPIPS to full, chunks <= 9, {LABELS[a]}", len(g), N * 10, g.lpips.max() if len(g) else np.inf)
    first = f[f.chunk == 10]                # the first eviction is before chunk 10, so every arm must have left `full` there
    add("sessions and arms whose chunk 10 still equals full", len(first), N * 4, int((first.lpips <= 0).sum()))
    for w in DECISION_WINDOWS:
        t = sessions(f, w)
        add(f"sessions with all four arms, {w}", len(t), N, 0)
    g = f[f.chunk.between(*WINDOWS["L"])]
    add("rows of window L", len(g), N * 4 * (WINDOWS["L"][1] - WINDOWS["L"][0] + 1), 0)
    for a in ARMS:
        n, bad = kept_mismatch(tr, a, seeds)
        add(f"chunks whose traced kept set differs from the simulation, {LABELS[a]}", n, N, bad)
    host = tr["host_kv_bytes"].fillna(0) if "host_kv_bytes" in tr else pd.Series(0, index=tr.index)
    add("arm chunks with K/V in host memory", int(len(tr)), n_runs * CHUNKS, int((host > 0).sum()))
    files = differ = 0
    for wl, seed in REGRESSION.items():
        rel = Path(f"lingbot/{wl}/{TAGS['sw9']}/clean-seed{seed}")
        n, x = s23._identical(runs / rel, root / "rq2_sweep" / rel, 60)
        files, differ = files + n, differ + x
    add("seed-0 regression keyframes differing from rq2_sweep's, 0-60", files, 2 * 61, differ)
    return pd.DataFrame(rows)


def cost_table(runs: Path) -> pd.DataFrame:
    t = load_traces(runs)
    rows = []
    for a, tag in TAGS.items():
        g = t[(t.policy == tag) & (t.seed != 0)]
        if len(g):
            rows.append({"arm": LABELS[a], "runs": g.groupby(["workload", "seed"]).ngroups, "gpu_kv_gib_last": g[g.chunk_idx == CHUNKS - 1].kv_bytes.mean() / style.GIB,
                         "peak_gib_max": g.mem_peak_bytes.max() / style.GIB, "chunk_s_sum": g.groupby(["workload", "seed"]).t_chunk_ms.sum().mean() / 1e3,
                         "chunk_s_median_38_60": g[g.chunk_idx >= 38].t_chunk_ms.median() / 1e3})
    return pd.DataFrame(rows)


# ---- figure -----------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, out: Path) -> Path:
    """Left: each arm - sink_window per chunk (40 sessions, 95% t band). Right: the E and L contrasts (decision rows starred)."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
    arms = ("w2", "w4", "w6")
    colors = dict(zip(arms, style.SERIES))
    ax = axes[0, 0]
    style.panel_title(ax, "Arm - sink_window 1+8 per chunk, 40 sessions (95% t band)")
    p = f.pivot_table(index=["chunk", "workload", "seed"], columns="arm", values="lpips").dropna()
    for a, col in colors.items():
        d = (p[a] - p.sw9).groupby("chunk").agg(["mean", "count", "std"])
        d = d[d.index >= 8]
        h = r.T975[N - 1] * d["std"] / np.sqrt(d["count"])
        ax.plot(d.index, d["mean"], color=col, **style.LINE)
        ax.fill_between(d.index, d["mean"] - h, d["mean"] + h, color=col, alpha=0.12, linewidth=0)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    for lo, hi in (WINDOWS["E"], WINDOWS["L"]):
        ax.axvspan(lo - 0.5, hi + 0.5, color=TEXT_2, alpha=0.05, linewidth=0)
    ax.set_xlabel("Chunk (shaded: decision windows)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS to `full` (negative = arm closer)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    style.panel_title(ax, "Mean over the decision windows, 95% t CI (* decides)")
    c = con[con["set"] == "own"].set_index(["window", "contrast"])
    y, ticks = 0.0, []
    for d, (a, b) in CONTRASTS.items():
        for win in DECISION_WINDOWS:
            row = c.loc[(win, name(a, b))]
            ax.errorbar(row.diff_mean, y, xerr=[[row.diff_mean - row.ci_lo], [row.ci_hi - row.diff_mean]], fmt="o", color=colors[a], capsize=3, markersize=8)
            ticks.append((y, f"{d}: {name(a, b)}, {win} *"))
            y -= 1
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-s20.EQUIV, s20.EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_xlabel("Δ LPIPS (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[a], linewidth=2) for a in arms]
    return style.finish(fig, "RQ3 phase B · stage 24: LingBot at 9, against the 61-chunk `full`", handles,
                        [f"{LABELS[a]} - sink_window" for a in arms], out)


# ---- driver -----------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path) -> list[Path]:
    runs = r._abs(runs)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, fname: str) -> None:
        if len(df):
            df.to_csv(out / fname, index=False, float_format="%.4f")
            written.append(out / fname)

    save(kept_table(), "kept.csv")
    if r._abs("figures/rq3_lingbot61_sweep/contrast.csv").exists():
        save(sd_table(), "sd.csv")
    save(mde_table(), "mde.csv")
    save(power_table(), "power.csv")
    fid = load_fidelity(runs) if runs.exists() else pd.DataFrame()
    f = curves(fid)
    if len(sessions(f, "L")) < 2:
        return written
    con = contrast_table(f)
    ck, ceil = checks(f, runs), ceiling_table(f)
    reads = con[(con["set"] == "own") & con.decides].set_index(["row", "window"]).reading
    halves = {(d, w): tuple(con[(con["set"] == s) & (con.row == d) & (con.window == w)].reading.iloc[0] for s in ("own_loops", "own_oab"))
              for d in CONTRASTS for w in DECISION_WINDOWS}
    no_room = {w for w in DECISION_WINDOWS if len(ceil) and (ceil[ceil.window == w].level_over_cross_seed >= NO_ROOM).any()}
    ok = bool(ck.ok.all())
    d1 = {w: reads[("D1", w)] for w in DECISION_WINDOWS}
    rule = rule_verdict(d1, {w: halves["D1", w] for w in DECISION_WINDOWS},
                        {w for w in no_room if not d1[w].startswith("shown")})
    split = {w: split_verdict(reads["D2", w], reads["D3", w], halves["D2", w], halves["D3", w], w in no_room) for w in DECISION_WINDOWS}
    save(con, "contrast.csv")
    save(pd.concat([pd.DataFrame([{"window": w, "set": s, "arm": LABELS[a], "sessions": len(t), "lpips_mean": t[a].mean(), "lpips_sd": t[a].std(ddof=1)}
                                  for a in ARMS]) for w in WINDOWS for s, t in s21.halves(sessions(f, w)).items()]), "levels.csv")
    save(ceil, "ceiling.csv")
    save(ck, "checks.csv")
    save(cost_table(runs), "cost.csv")
    save(pd.DataFrame([{"gates_ok": ok, **{f"D1_{w}": d1[w] for w in DECISION_WINDOWS}, "rule_verdict": rule if ok else "gate failed",
                        **{f"split_verdict_{w}": split[w] if ok else "gate failed" for w in DECISION_WINDOWS}}]), "verdict.csv")
    t = pd.concat([sessions(f, w).assign(window=w) for w in DECISION_WINDOWS])
    save(t.assign(shape=t.workload.map(s20.short)).sort_values(["window", "shape", "workload"]), "scene_values.csv")
    written.append(plot(f, con, out / "lingbot9.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot9"))
    a = ap.parse_args()
    for p in make(a.root, a.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
