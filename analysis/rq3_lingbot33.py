"""RQ3 phase B stage 25: LingBot at budget 33, against the 61-chunk `full` of stage 23.

    python analysis/rq3_lingbot33.py runs/rq3_lingbot33 --out figures/rq3_lingbot33
    python scripts/make_figures.py --only rq3_lingbot33

Four arms with the same 33 past chunks on stage 23's 40 (scene, own seed) sessions: `sink_window` 1+32 and `coverage gap` per
scene 1+2+30, 1+16+16, 1+28+4. The first eviction is before chunk 34, so within 61 chunks at most 27 chunks are evicted and
every split with k >= 16 keeps every other past chunk: 1+16+16 covers history as 1+2+30 does (1.015x the distance to the kept set
over 38-60) with an 8x longer recent window; 1+28+4 is at 1.58x (between the 1.31x and 1.99x splits of stages 23-24), the positive control that coverage costs. Stages 23-24 could not
separate a longer window from worse coverage; this one can.

Outcome: LPIPS to the same-seed `full` (runs/rq3_lingbot61), mean per session over the decision window W = 38-60 (stage 23's
and stage 24's L, the same chunk numbers), t CI over the 40 sessions.

Rule (docs/results/rq3.md, stage 25; fixed before submitting). Reading per row as stage 21 (`rq3_lingbot17_split.reading`).
  rule row (alone): D1 = 1+2+30 - sink_window 1+32 over W.
  split family (Holm over 2): D2 = 1+28+4 - 1+2+30 (worse coverage, longer window), D3 = 1+16+16 - 1+2+30 (equal coverage,
  longer window), over W.
  `rule_verdict` from D1, `split_verdict` from D2 and D3. `(path-dependent)`: a row shown in opposite directions on the loops and
  the out-and-back scenes. `(no room)`: a row not shown while the loops' 1+2+30 level is >= 0.9 of their cross-seed distance in W.
  `gate failed` if a row of checks.csv is off.

Files, pre-run (no run needed): kept.csv, sd.csv, mde.csv, power.csv, share.csv. Once the runs are scored: contrast.csv,
levels.csv, ceiling.csv, checks.csv, cost.csv, scene_values.csv, budgets.csv, verdict.csv, lingbot33.png.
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

FULL, N, CHUNKS, BUDGET = s20.FULL, 40, 61, 33
FIRST_EVICTION = BUDGET + 1                                          # chunk 34 has 34 past chunks, 33 kept
WINDOW_OF = {"w2": 2, "w16": 16, "w28": 28}
CFG = {**{a: {"name": "coverage", "sink": 1, "window": w, "k": 32 - w, "spread": "gap", "per_scene": True} for a, w in WINDOW_OF.items()},
       "sw33": {"name": "sink_window", "sink": 1, "window": 32}}
LABELS = {**{a: f"1+{w}+{32 - w}" for a, w in WINDOW_OF.items()}, "sw33": "sink_window 1+32"}
TAGS = {**{a: f"coverage-k{32 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for a, w in WINDOW_OF.items()},
        "sw33": "sink_window-sink1-window32"}
ARMS = tuple(CFG)
WINDOWS = {"W": (38, 60), "34-60": (34, 60), "34-53": (34, 53), "34-47": (34, 47), "48-60": (48, 60), "38-48": (38, 48), "49-60": (49, 60)}
DECISION = "W"
D1, D2, D3 = ("w2", "sw33"), ("w28", "w2"), ("w16", "w2")
CONTRASTS = {"D1": D1, "D2": D2, "D3": D3}
FAMILIES = (("D1",), ("D2", "D3"))
REPORTED = [("w28", "w16"), ("w16", "sw33"), ("w28", "sw33")]
REGRESSION = {"rq2_loop_5": 0, "rq2_loop_72": 0}                    # sink_window 1+32, seed 0 = rq2_sweep
NO_ROOM = 0.9
REF_EXP = "rq3_lingbot61"
PEAK_HEADROOM_GIB = 8.0           # an arm's peak must stay this far below the GPU's memory (near-OOM pitfall: ~2 GiB)
CHUNK0_ALLOC_MAX_GIB = 43.5       # stage 23-24 sessions start at 42.4-42.9 GiB; a leaked session at 33 would add ~117


def name(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


# ---- pre-run ------------------------------------------------------------------------------------------------------------

def _hist() -> dict[str, dict[str, dict[int, list[int]]]]:
    seeds = s21.seeds_map()
    return {a: {w: simulate(cfg, w, s, CHUNKS) for w, s in seeds.items()} for a, cfg in CFG.items()}


def kept_table(hist: dict | None = None) -> pd.DataFrame:
    """Per window and arm, over the 40 sessions and the window's chunks: mean distance from a past chunk to the nearest kept one
    (and its ratio to 1+2+30's), the farthest past chunk, contiguous recent chunks, kept chunks shared with 1+2+30, distinct kept
    sets at the window's last chunk."""
    hist = hist or _hist()
    rows = []
    for win, (lo, hi) in WINDOWS.items():
        base = None
        for a in ("w2", *[x for x in ARMS if x != "w2"]):
            dist, hole, run, share, scene = [], [], [], [], []
            for w, hh in hist[a].items():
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
            m = float(np.mean(dist))
            base = base or m
            rows.append({"window": win, "chunks": f"{lo}-{hi}", "arm": LABELS[a], "dist_to_kept_mean": m, "ratio_to_1+2+30": m / base,
                         "dist_lo": min(scene), "dist_hi": max(scene), "farthest_past_chunk_mean": np.mean(hole),
                         "contiguous_recent_mean": np.mean(run), "kept_shared_with_1+2+30": np.mean(share),
                         "distinct_sets_at_end": len({tuple(x[hi]) for x in hist[a].values()})})
    return pd.DataFrame(rows)


SD_SOURCES = {   # (figure set, window, contrast) -> label; own-seed 40-session contrasts of stages 21, 23, 24
    ("figures/rq3_lingbot17_split", "18-37", "1+8+8 - 1+2+14"): "stage 21, 1+8+8 - 1+2+14, 18-37 (equal coverage)",
    ("figures/rq3_lingbot17_split", "18-37", "1+4+12 - 1+2+14"): "stage 21, 1+4+12 - 1+2+14, 18-37 (equal coverage)",
    ("figures/rq3_lingbot61_sweep", "18-37", "1+2+14 - sink_window 1+16"): "stage 23, D1, 18-37",
    ("figures/rq3_lingbot61_sweep", "38-60", "1+2+14 - sink_window 1+16"): "stage 23, D1, 38-60",
    ("figures/rq3_lingbot61_sweep", "38-60", "1+12+4 - 1+2+14"): "stage 23, D2, 38-60",
    ("figures/rq3_lingbot61_sweep", "38-60", "1+8+8 - 1+2+14"): "stage 23, D3, 38-60",
    ("figures/rq3_lingbot9", "E", "1+2+6 - sink_window 1+8"): "stage 24, D1, E (10-29)",
    ("figures/rq3_lingbot9", "E", "1+6+2 - 1+2+6"): "stage 24, D2, E",
    ("figures/rq3_lingbot9", "E", "1+4+4 - 1+2+6"): "stage 24, D3, E",
    ("figures/rq3_lingbot9", "L", "1+2+6 - sink_window 1+8"): "stage 24, D1, L (38-60)",
}


def sd_table() -> pd.DataFrame:
    """Session SD (and mean) of the earlier own-seed contrasts: the inputs of the power table."""
    rows = []
    for (fig, win, con), label in SD_SOURCES.items():
        p = r._abs(f"{fig}/contrast.csv")
        if not p.exists():
            continue
        c = pd.read_csv(p)
        c = c[(c["set"] == "own") & (c.window == win) & (c.contrast == con)]
        if len(c):
            rows.append({"source": label, "sessions": int(c.sessions.iloc[0]), "diff_mean": c.diff_mean.iloc[0], "sd": c.sd.iloc[0]})
    return pd.DataFrame(rows)


def t_quantile(p: float, df: int) -> float:
    x = np.linspace(0, 8, 80001)
    return float(np.interp(1 - p, s21.t_cdf(x, df), x))


POWER_SDS = (0.035, 0.045, 0.055, 0.065, 0.08)       # spans the sd.csv values (0.035-0.078)
CRIT = {"one_row": 0.025, "first_of_2": 0.0125}    # one-sided tail of the t test: D1 alone / Holm's first step over D2, D3


def mde_table() -> pd.DataFrame:
    """Smallest true mean detected with 80% at 40 sessions (one row; Holm's first step over 2), and the largest |mean| that can
    still read `equivalent` (CI inside ±0.03)."""
    rows = []
    for sd in POWER_SDS:
        se = sd / np.sqrt(N)
        rows.append({"session_sd": sd, "ci_half_width": r.T975[N - 1] * se,
                     **{f"mde80_{k}": (t_quantile(q, N - 1) + 0.85) * se for k, q in CRIT.items()},
                     "max_mean_still_equivalent": max(s20.EQUIV - r.T975[N - 1] * se, 0.0)})
    return pd.DataFrame(rows)


def power_table(draws: int = 20000) -> pd.DataFrame:
    """P(shown, right sign) of one decision row of 40 sessions, alone or at Holm's first step over 2 (the worst case: the other row
    must be smaller), and P(equivalent) (not shown, CI inside ±0.03; the reading's order: shown first)."""
    rows = []
    for sd in POWER_SDS:
        z = np.random.default_rng(0).normal(0, sd, (draws, N))
        for eff in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06):
            x = z + eff
            m, se = x.mean(1), x.std(1, ddof=1) / np.sqrt(N)
            t = m / se
            hw = r.T975[N - 1] * se
            out = {}
            for k, q in CRIT.items():
                crit = t_quantile(q, N - 1)
                shown = np.abs(t) > crit
                out[f"p_shown_{k}"] = shown.mean() if eff == 0 else (t > crit).mean()
                out[f"p_equivalent_{k}"] = (~shown & (np.abs(m) + hw <= s20.EQUIV)).mean()
            rows.append({"session_sd": sd, "effect": eff, **out})
    return pd.DataFrame(rows)


def share_model(ratio: float, a: float = 1.2) -> float:
    """Share of the rule's gain given up by a split whose coverage is `ratio` times 1+2+B's: 1 - exp(-a log2 ratio). a = 1.2 fits
    the four split shares of stages 23-24 (ratio 1.31: 36% at 17 over 38-60, 40% at 9 over 10-29; 1.99: 73%, 71%); stage 21's
    equal-coverage splits at 17 (+0.013, -0.009 over 18-37) are consistent with ~0. Used for the stage 25 predictions only."""
    return float(1 - np.exp(-a * np.log2(ratio)))


def share_table(kept: pd.DataFrame) -> pd.DataFrame:
    """The coverage model's prediction for each split in W, next to the fitted points (stages 23-24)."""
    k = kept[kept.window == DECISION].set_index("arm")
    rows = [{"stage": "23 (17, 38-60)", "split": "1+8+8", "ratio": 1.31, "observed_share": 0.36},
            {"stage": "23 (17, 38-60)", "split": "1+12+4", "ratio": 1.99, "observed_share": 0.73},
            {"stage": "24 (9, 10-29)", "split": "1+4+4", "ratio": 1.31, "observed_share": 0.40},
            {"stage": "24 (9, 10-29)", "split": "1+6+2", "ratio": 1.99, "observed_share": 0.71}]
    rows += [{"stage": "25 (33, 38-60), predicted", "split": LABELS[a], "ratio": float(k.loc[LABELS[a], "ratio_to_1+2+30"]), "observed_share": np.nan}
             for a in ("w16", "w28")]
    return pd.DataFrame([{**x, "model_share": share_model(x["ratio"])} for x in rows])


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
    """All contrasts over every window and set; the decision rows (own set, W; D1 alone, D2 and D3 with Holm over 2) carry the
    adjusted p."""
    tables = {(win, s): t for win in WINDOWS for s, t in s21.halves(sessions(f, win)).items()}
    own = tables.get((DECISION, "own"))
    adj = {}
    if own is not None:
        for fam in FAMILIES:
            adj.update(zip(fam, s21.holm([s21.t_p((own[CONTRASTS[d][0]] - own[CONTRASTS[d][1]]).values) for d in fam])))
    rows = []
    for (win, s), t in tables.items():
        for d, (a, b) in list(CONTRASTS.items()) + [(None, x) for x in REPORTED]:
            diff = (t[a] - t[b]).dropna()
            decides = s == "own" and win == DECISION and d is not None
            pr = adj[d] if decides else s21.t_p(diff.values)
            read, lo, hi = s21.reading(diff.values, pr)
            rows.append({"window": win, "set": s, "row": d or "reported", "contrast": name(a, b), "decides": decides, "sessions": len(diff),
                         "diff_mean": diff.mean(), "ci_lo": lo, "ci_hi": hi, "sd": diff.std(ddof=1), "p": s21.t_p(diff.values),
                         "p_holm": adj[d] if decides else np.nan, "first_closer": int((diff < 0).sum()), "median": diff.median(),
                         "reading": read})
    return pd.DataFrame(rows)


def _path(half: tuple) -> str:
    return " (path-dependent)" if set(half) == {"shown < 0", "shown > 0"} else ""


def rule_verdict(d1: str, half: tuple = (), no_room: bool = False) -> str:
    """D1 = 1+2+30 - sink_window 1+32 over W."""
    out = {"shown < 0": "the spread rule beats sink_window at 33", "shown > 0": "recency wins at 33",
           "equivalent": "no gain at 33"}.get(d1, "not told apart")
    if no_room and not d1.startswith("shown"):
        out += " (no room)"
    return out + _path(half)


def split_verdict(d2: str, d3: str, half2: tuple = (), half3: tuple = (), no_room: bool = False) -> str:
    """D2 = 1+28+4 - 1+2+30 (coverage 1.58x, window 28), D3 = 1+16+16 - 1+2+30 (coverage 1.015x, window 16)."""
    if "shown < 0" in (d2, d3):
        out = "a longer recent window helps: " + ", ".join(n for n, x in (("1+28+4", d2), ("1+16+16", d3)) if x == "shown < 0")
    elif d2 == "shown > 0" and d3 == "equivalent":
        out = "coverage, not the window, sets the cost"
    elif d2 == d3 == "shown > 0":
        out = "a long window costs even at equal coverage"
    elif d2 == "shown > 0":
        out = "coverage costs; the window at equal coverage not bounded"
    elif d3 == "shown > 0":
        out = "inconsistent (the equal-coverage split shown alone), no claim"
    elif d2 == d3 == "equivalent":
        out = "neither the window (2-28) nor coverage (to 1.58x) matters at 33"
    else:
        out = "not told apart"
    if no_room and not all(x.startswith("shown") for x in (d2, d3)):
        out += " (no room)"
    return out + (_path(half2) or _path(half3))


# ---- ceiling --------------------------------------------------------------------------------------------------------------

def ceiling_table(f: pd.DataFrame) -> pd.DataFrame:
    """Cross-seed distance of `full` over W (loops, 20 scenes): stage 23's stand-ins (they truncate), and the loops' 1+2+30 level
    as a share of it."""
    rows = []
    g61 = load_fidelity(r._abs("runs/rq3_lingbot61"))
    for pol, label in ((s23.TAGS["w2"], "stage 23 1+2+14, seed 0"), (s20.REF32, "1+32, seed 0")):
        x = g61[(g61.policy == FULL) & (g61.seed != 0) & (g61.ref_seed == 0) & (g61.ref_policy == pol) & g61.workload.str.startswith("rq2_loop")
                & g61.chunk.between(*WINDOWS[DECISION])] if len(g61) else g61
        if len(x):
            rows.append((label, x.groupby("workload").lpips.mean().mean()))
    t = sessions(f, DECISION)
    lv = t[t.workload.map(s20.short) == "loops"].w2.mean() if len(t) else np.nan
    return pd.DataFrame([{"window": DECISION, "against": label, "cross_seed_lpips": cs, "loops_1+2+30_level": lv, "level_over_cross_seed": lv / cs}
                         for label, cs in rows])


def budgets_table(con: pd.DataFrame) -> pd.DataFrame:
    """D1 over 38-60 and the 20 chunks from the first eviction at 9 (stage 24), 17 (stage 23) and 33 (here); descriptive."""
    rows = []
    for budget, fig, wins, label in ((9, "figures/rq3_lingbot9", ("L", "E"), "1+2+6 - sink_window 1+8"),
                                     (17, "figures/rq3_lingbot61_sweep", ("38-60", "18-37"), "1+2+14 - sink_window 1+16")):
        p = r._abs(f"{fig}/contrast.csv")
        if p.exists():
            c = pd.read_csv(p)
            for win, what in zip(wins, ("38-60", "first 20 after eviction")):
                x = c[(c["set"] == "own") & (c.window == win) & (c.contrast == label)]
                if len(x):
                    rows.append({"budget": budget, "window": what, "chunks": win, "contrast": label, "diff_mean": x.diff_mean.iloc[0],
                                 "ci_lo": x.ci_lo.iloc[0], "ci_hi": x.ci_hi.iloc[0]})
    c = con[con["set"] == "own"]
    for win, what in (("W", "38-60"), ("34-53", "first 20 after eviction")):
        x = c[(c.window == win) & (c.contrast == name(*D1))]
        if len(x):
            rows.append({"budget": BUDGET, "window": what, "chunks": f"{WINDOWS[win][0]}-{WINDOWS[win][1]}", "contrast": name(*D1),
                         "diff_mean": x.diff_mean.iloc[0], "ci_lo": x.ci_lo.iloc[0], "ci_hi": x.ci_hi.iloc[0]})
    return pd.DataFrame(rows)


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
    last = FIRST_EVICTION - 1
    for a in ARMS:
        files = differ = 0
        for d in sorted((runs / "lingbot").glob(f"*/{TAGS[a]}/clean-seed*")):
            if d.name.endswith("seed0"):
                continue
            n, x = s23._identical(d, root / REF_EXP / "lingbot" / d.parent.parent.name / FULL / d.name, last)
            files, differ = files + n, differ + x
        add(f"keyframes of chunks 0-{last} differing from rq3_lingbot61's full, {LABELS[a]}", files, N * FIRST_EVICTION, differ)
    for a in ARMS:
        g = f[(f.arm == a) & (f.chunk <= last)]
        add(f"max LPIPS to full, chunks <= {last}, {LABELS[a]}", len(g), N * FIRST_EVICTION, g.lpips.max() if len(g) else np.inf)
    first = f[f.chunk == FIRST_EVICTION]          # every arm evicts before chunk 34, so it must have left `full` there
    add(f"sessions and arms whose chunk {FIRST_EVICTION} still equals full", len(first), N * 4, int((first.lpips <= 0).sum()))
    add("sessions with all four arms, W", len(sessions(f, DECISION)), N, 0)
    g = f[f.chunk.between(*WINDOWS[DECISION])]
    add("rows of window W", len(g), N * 4 * (WINDOWS[DECISION][1] - WINDOWS[DECISION][0] + 1), 0)
    for a in ARMS:
        n, bad = kept_mismatch(tr, a, seeds)
        add(f"chunks whose traced kept set differs from the simulation, {LABELS[a]}", n, N, bad)
    host = tr["host_kv_bytes"].fillna(0) if "host_kv_bytes" in tr else pd.Series(0, index=tr.index)
    add("arm chunks with K/V in host memory", int(len(tr)), n_runs * CHUNKS, int((host > 0).sum()))
    runs_mem = tr.groupby(["policy", "workload", "seed"])
    head = (runs_mem.gpu_mem_bytes.first() - runs_mem.mem_peak_bytes.max()) / style.GIB if "gpu_mem_bytes" in tr else pd.Series(dtype=float)
    add(f"runs whose peak comes within {PEAK_HEADROOM_GIB:.0f} GiB of the GPU's memory", len(head), n_runs, int((head < PEAK_HEADROOM_GIB).sum()))
    c0 = tr[tr.chunk_idx == 0].mem_alloc_bytes / style.GIB
    add(f"sessions starting above {CHUNK0_ALLOC_MAX_GIB} GiB allocated (a leaked session)", len(c0), n_runs, int((c0 > CHUNK0_ALLOC_MAX_GIB).sum()))
    files = differ = 0
    for wl, seed in REGRESSION.items():
        rel = Path(f"lingbot/{wl}/{TAGS['sw33']}/clean-seed{seed}")
        n, x = s23._identical(runs / rel, root / "rq2_sweep" / rel, CHUNKS - 1)
        files, differ = files + n, differ + x
    add("seed-0 regression keyframes differing from rq2_sweep's, 0-60", files, 2 * CHUNKS, differ)
    return pd.DataFrame(rows)


def cost_table(runs: Path) -> pd.DataFrame:
    t = load_traces(runs)
    rows = []
    for a, tag in TAGS.items():
        g = t[(t.policy == tag) & (t.seed != 0)]
        if len(g):
            rows.append({"arm": LABELS[a], "runs": g.groupby(["workload", "seed"]).ngroups, "gpu_kv_gib_last": g[g.chunk_idx == CHUNKS - 1].kv_bytes.mean() / style.GIB,
                         "peak_gib_max": g.mem_peak_bytes.max() / style.GIB, "reserved_gib_max": g.mem_reserved_bytes.max() / style.GIB,
                         "chunk_s_sum": g.groupby(["workload", "seed"]).t_chunk_ms.sum().mean() / 1e3,
                         "chunk_s_median_38_60": g[g.chunk_idx >= 38].t_chunk_ms.median() / 1e3})
    return pd.DataFrame(rows)


# ---- figure -----------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, out: Path) -> Path:
    """Left: each arm - sink_window per chunk (40 sessions, 95% t band). Right: the W contrasts (decision rows starred) and the
    reported windows of D1."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
    arms = ("w2", "w16", "w28")
    colors = dict(zip(arms, style.SERIES))
    ax = axes[0, 0]
    style.panel_title(ax, "Arm - sink_window 1+32 per chunk, 40 sessions (95% t band)")
    p = f.pivot_table(index=["chunk", "workload", "seed"], columns="arm", values="lpips").dropna()
    for a, col in colors.items():
        d = (p[a] - p.sw33).groupby("chunk").agg(["mean", "count", "std"])
        d = d[d.index >= FIRST_EVICTION - 2]
        h = r.T975[N - 1] * d["std"] / np.sqrt(d["count"])
        ax.plot(d.index, d["mean"], color=col, **style.LINE)
        ax.fill_between(d.index, d["mean"] - h, d["mean"] + h, color=col, alpha=0.12, linewidth=0)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    lo, hi = WINDOWS[DECISION]
    ax.axvspan(lo - 0.5, hi + 0.5, color=TEXT_2, alpha=0.05, linewidth=0)
    ax.set_xlabel("Chunk (shaded: decision window)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS to `full` (negative = arm closer)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    style.panel_title(ax, "Mean over the window, 95% t CI (* decides)")
    c = con[con["set"] == "own"].set_index(["window", "contrast"])
    y, ticks = 0.0, []
    for d, (a, b) in CONTRASTS.items():
        for win in (DECISION, "34-53") if d == "D1" else (DECISION,):
            row = c.loc[(win, name(a, b))]
            ax.errorbar(row.diff_mean, y, xerr=[[row.diff_mean - row.ci_lo], [row.ci_hi - row.diff_mean]], fmt="o", color=colors[a], capsize=3,
                        markersize=8 if win == DECISION else 5)
            ticks.append((y, f"{d}: {name(a, b)}, {'38-60 *' if win == DECISION else win}"))
            y -= 1
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-s20.EQUIV, s20.EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_xlabel("Δ LPIPS (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[a], linewidth=2) for a in arms]
    return style.finish(fig, "RQ3 phase B · stage 25: LingBot at 33, against the 61-chunk `full`", handles,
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

    kept = kept_table()
    save(kept, "kept.csv")
    save(share_table(kept), "share.csv")
    save(sd_table(), "sd.csv")
    save(mde_table(), "mde.csv")
    save(power_table(), "power.csv")
    fid = load_fidelity(runs) if runs.exists() else pd.DataFrame()
    f = curves(fid)
    if len(sessions(f, DECISION)) < 2:
        return written
    con = contrast_table(f)
    ck, ceil = checks(f, runs), ceiling_table(f)
    reads = con[(con["set"] == "own") & con.decides].set_index("row").reading
    halves = {d: tuple(con[(con["set"] == s) & (con.row == d) & (con.window == DECISION)].reading.iloc[0] for s in ("own_loops", "own_oab"))
              for d in CONTRASTS}
    no_room = bool(len(ceil) and (ceil.level_over_cross_seed >= NO_ROOM).any())
    ok = bool(ck.ok.all())
    rule = rule_verdict(reads["D1"], halves["D1"], no_room)
    split = split_verdict(reads["D2"], reads["D3"], halves["D2"], halves["D3"], no_room)
    save(con, "contrast.csv")
    save(pd.concat([pd.DataFrame([{"window": w, "set": s, "arm": LABELS[a], "sessions": len(t), "lpips_mean": t[a].mean(), "lpips_sd": t[a].std(ddof=1)}
                                  for a in ARMS]) for w in WINDOWS for s, t in s21.halves(sessions(f, w)).items()]), "levels.csv")
    save(ceil, "ceiling.csv")
    save(ck, "checks.csv")
    save(cost_table(runs), "cost.csv")
    save(budgets_table(con), "budgets.csv")
    save(pd.DataFrame([{"gates_ok": ok, **{d: reads[d] for d in CONTRASTS}, "rule_verdict": rule if ok else "gate failed",
                        "split_verdict": split if ok else "gate failed"}]), "verdict.csv")
    t = sessions(f, DECISION)
    save(t.assign(shape=t.workload.map(s20.short)).sort_values(["shape", "workload"]), "scene_values.csv")
    written.append(plot(f, con, out / "lingbot33.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot33"))
    a = ap.parse_args()
    for p in make(a.root, a.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
