"""RQ3 phase B stage 26: the longest recent window at no coverage cost, LingBot at 33, on held-out sessions with new `full` references.

    python analysis/rq3_lingbot33_held.py runs/rq3_lingbot33_held --out figures/rq3_lingbot33_held
    python scripts/make_figures.py --only rq3_lingbot33_held

Stage 25 left a candidate rule untested: keep the longest recent window whose spread slots still reach every other evicted chunk
(1+16+16 at 33 within 61 chunks: 1.015x 1+2+30's distance to the kept set). Four arms with the same 33 past chunks: 1+16+16, 1+2+30
(per-scene random ties, the rule of stages 20-25), 1+2+30 with ties to the oldest (fixed schedule: 1+2+30's coverage exactly, and on
average as long a recent run as 1+16+16), `sink_window` 1+32. New sessions: stage 23's 40 scenes with new seeds (stage 23's seed
+ 40 = batch 1; + 80 = batch 2, run only if the interim says continue), each with its own new 61-chunk `full` (runs/rq3_lingbot61_held).

Outcome: LPIPS to the same-seed `full`, mean per session over W = 38-60; the unit is the scene (the mean of its sessions), t CI
over the 40 scenes.

Rule (docs/results/rq3.md, stage 26; fixed before submitting). Reading per row as stage 21 (`rq3_lingbot17_split.reading`), each
decision row alone (no adjustment: each answers its own question):
  D1 = 1+2+30 - sink_window 1+32 (replication of stage 25's D1) -> `rule_verdict`;
  H = 1+16+16 - 1+2+30 and R = 1+16+16 - sink_window 1+32 -> `window_verdict` (the candidate beats both only if both are shown < 0,
  an intersection-union test);
  T = 1+2+30 oldest-tie - 1+2+30 -> `tie_verdict`.
  Interim (batch 1 only, 40 sessions): stop for futility if both H and T have mean >= 0 over W; then the verdicts are read on batch 1
  and marked "(stopped at 40)". Otherwise batch 2 runs and the verdicts are read on the 40 scenes' two-session means.
  `(no room)`: a row not shown while the loops' 1+2+30 level is >= 0.9 of their exact cross-seed distance in W (new `full` against
  stage 23's `full` of the same scene). `(path-dependent)`: shown in opposite directions on the loops and the out-and-back scenes.
  `gate failed` if a row of checks.csv is off.

Files, pre-run (no run needed): kept.csv, sd.csv, power.csv, mde.csv. Once runs are scored: interim.csv, contrast.csv, levels.csv,
ceiling.csv, checks.csv, cost.csv, scene_values.csv, verdict.csv, lingbot33_held.png.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rq3_lingbot17 as s20
import rq3_lingbot17_split as s21
import rq3_lingbot33 as s25
import rq3_lingbot61_sweep as s23
import rq3_retention as r
import style
from load import load_fidelity, load_traces
from style import TEXT_2

from simulate_kept import simulate  # s21 put scripts/rq3 on the path

FULL, N, CHUNKS, BUDGET = s20.FULL, 40, 61, 33
FIRST_EVICTION = BUDGET + 1
CFG = {"w16": s25.CFG["w16"], "w2": s25.CFG["w2"],
       "w2o": {"name": "coverage", "sink": 1, "window": 2, "k": 30, "spread": "gap"},   # no per_scene: ties drop the oldest
       "sw33": s25.CFG["sw33"]}
LABELS = {"w16": "1+16+16", "w2": "1+2+30", "w2o": "1+2+30 oldest-tie", "sw33": "sink_window 1+32"}
TAGS = {**{a: s25.TAGS[a] for a in ("w16", "w2", "sw33")}, "w2o": "coverage-k30-sink1-spreadgap-window2"}
ARMS = tuple(CFG)
OFFSETS = {1: 40, 2: 80}                          # batch -> seed offset from the scene's stage 23 seed
WINDOWS = s25.WINDOWS
DECISION = "W"
ROWS = {"D1": ("w2", "sw33"), "H": ("w16", "w2"), "R": ("w16", "sw33"), "T": ("w2o", "w2")}
REPORTED = [("w2o", "w16"), ("w2o", "sw33")]
POOLED = ("D1", "H", "R")                         # rows that stage 25 also ran (reported with its sessions added)
NO_ROOM = 0.9
REF_EXP, STAGE23, STAGE25 = "rq3_lingbot61_held", "rq3_lingbot61", "runs/rq3_lingbot33"
REGRESSION = ("rq2_loop_5", 1)                    # `full`, = rq3_lingbot61's, 61 of 61
GPU_CHUNKS = 28                                   # `full`'s host_kv G
PEAK_HEADROOM_GIB, CHUNK0_ALLOC_MAX_GIB = s25.PEAK_HEADROOM_GIB, s25.CHUNK0_ALLOC_MAX_GIB


def name(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


@functools.lru_cache(maxsize=1)
def _stage23_seeds() -> dict[str, int]:
    return s21.seeds_map()


def held_seeds(batches=(1,)) -> dict[str, list[int]]:
    """Workload -> its new seeds (stage 23's seed + the batch offset)."""
    return {w: [s + OFFSETS[b] for b in batches] for w, s in _stage23_seeds().items()}


def batch_of(workload: str, seed: int) -> int | None:
    off = seed - _stage23_seeds().get(workload, -10**6)
    return next((b for b, o in OFFSETS.items() if o == off), None)


# ---- pre-run ------------------------------------------------------------------------------------------------------------

def _hist(batches=(1, 2)) -> dict[str, dict[tuple[str, int], dict[int, list[int]]]]:
    return {a: {(w, s): simulate(cfg, w, s, CHUNKS) for w, ss in held_seeds(batches).items() for s in ss} for a, cfg in CFG.items()}


def kept_table(hist: dict | None = None) -> pd.DataFrame:
    """Per window and arm, over the sessions and the window's chunks: mean distance from a past chunk to the nearest kept one (ratio
    to 1+2+30's), contiguous recent chunks, age of the youngest evicted chunk, kept chunks shared with 1+2+30 and with 1+16+16, distinct
    kept sets at the window's last chunk."""
    hist = hist or _hist()
    rows = []
    for win, (lo, hi) in WINDOWS.items():
        base = None
        for a in ("w2", *[x for x in ARMS if x != "w2"]):
            dist, run, young, sh2, sh16 = [], [], [], [], []
            for key, hh in hist[a].items():
                for c in range(lo, hi + 1):
                    kept = set(hh[c])
                    dist.append(np.abs(np.arange(c)[:, None] - np.asarray(hh[c])[None]).min(1).mean())
                    n = 0
                    while c - 1 - n in kept:
                        n += 1
                    run.append(n)
                    young.append(c - max(set(range(c)) - kept))
                    sh2.append(len(kept & set(hist["w2"][key][c])))
                    sh16.append(len(kept & set(hist["w16"][key][c])))
            m = float(np.mean(dist))
            base = base or m
            rows.append({"window": win, "chunks": f"{lo}-{hi}", "arm": LABELS[a], "sessions": len(hist[a]), "dist_to_kept_mean": m,
                         "ratio_to_1+2+30": m / base, "contiguous_recent_mean": np.mean(run), "youngest_evicted_age_mean": np.mean(young),
                         "kept_shared_with_1+2+30": np.mean(sh2), "kept_shared_with_1+16+16": np.mean(sh16),
                         "distinct_sets_at_end": len({tuple(x[hi]) for x in hist[a].values()})})
    return pd.DataFrame(rows)


SD_SOURCES = {   # stage 25's own-seed contrasts over W (38-60), 40 sessions -> the row they stand in for
    "1+2+30 - sink_window 1+32": "D1",
    "1+16+16 - 1+2+30": "H",
    "1+16+16 - sink_window 1+32": "R",
    "1+28+4 - 1+2+30": "T (proxy: a split against 1+2+30)",
}


def sd_table() -> pd.DataFrame:
    """Session SDs of stage 25's contrasts over W, and stage 20's split of one session's scatter into seed noise and scene effect
    (D1 at 17, 18-37, 20 loops, two seeds): the inputs of the power table."""
    rows = []
    p = r._abs("figures/rq3_lingbot33/contrast.csv")
    if p.exists():
        c = pd.read_csv(p)
        for con, row in SD_SOURCES.items():
            x = c[(c["set"] == "own") & (c.window == DECISION) & (c.contrast == con)]
            if len(x):
                rows.append({"source": f"stage 25, {con}, 38-60", "stands_for": row, "sessions": int(x.sessions.iloc[0]),
                             "diff_mean": x.diff_mean.iloc[0], "sd": x.sd.iloc[0], "noise_share": np.nan})
    p = r._abs("figures/rq3_lingbot17/seeds.csv")
    if p.exists():
        x = pd.read_csv(p).set_index("window").loc["18-37"]
        rows.append({"source": "stage 20, 1+2+14 - sink_window 1+16, 18-37, own vs seed 0", "stands_for": "noise share",
                     "sessions": int(x.scenes), "diff_mean": x.diff_own, "sd": float(np.hypot(x.noise_sd, x.scene_sd)),
                     "noise_share": x.noise_share})
    return pd.DataFrame(rows)


POWER_SD = {"H": 0.072, "T": 0.072, "R": 0.051, "D1": 0.071}     # sd.csv, rounded
NOISE_SHARES = (0.3, 0.6, 0.9)                                   # stage 20: 0.59; Matrix-Game (stage 16): 0.20-0.33 vs sink_window, 0.56-1.00 split vs split
EFFECTS = (0.0, -0.005, -0.01, -0.015, -0.02, -0.03, -0.045)
FUTILE = ("H", "T")


def _read(x: np.ndarray, eff: float) -> tuple[np.ndarray, np.ndarray]:
    """(shown with the true sign (any sign if eff == 0), equivalent) per draw of the t CI over the last axis."""
    n = x.shape[-1]
    m, se = x.mean(-1), x.std(-1, ddof=1) / np.sqrt(n)
    hw = r.T975[n - 1] * se
    shown = np.abs(m) > hw
    if eff:
        shown = shown & (np.sign(m) == np.sign(eff))
    return shown, ~(np.abs(m) > hw) & (np.abs(m) + hw <= s20.EQUIV)


def power_table(draws: int = 20000) -> pd.DataFrame:
    """Per row, session SD, noise share and true effect: P(stop at the interim) (this row's batch-1 mean >= 0: the rule needs H and T
    both, so for them it overstates stopping), and P(shown with the true sign) / P(equivalent) of the final reading (scene means of two
    sessions, not stopped); `p_equivalent_any` adds the stopped stages read `equivalent` on their 40 sessions. Next to them a single
    batch of 40 sessions (no interim)."""
    rows = []
    for row, sd in POWER_SD.items():
        for ns in NOISE_SHARES:
            for eff in EFFECTS:
                rng = np.random.default_rng(0)
                u = rng.normal(0, sd * np.sqrt(1 - ns), (draws, N))
                x1, x2 = (eff + u + rng.normal(0, sd * np.sqrt(ns), (draws, N)) for _ in range(2))
                stop = x1.mean(1) >= 0 if row in FUTILE else np.zeros(draws, bool)
                s80, e80 = _read((x1 + x2) / 2, eff)
                s40, e40 = _read(x1, eff)
                rows.append({"row": row, "session_sd": sd, "noise_share": ns, "scene_mean_sd": sd * np.sqrt(1 - ns / 2), "effect": eff,
                             "p_stop_interim": stop.mean(), "p_shown_final": (s80 & ~stop).mean(), "p_equivalent_final": (e80 & ~stop).mean(),
                             "p_equivalent_any": ((e80 & ~stop) | (e40 & stop)).mean(),
                             "p_shown_40_only": s40.mean(), "p_equivalent_40_only": e40.mean()})
    return pd.DataFrame(rows)


def mde_table() -> pd.DataFrame:
    """Smallest true |mean| shown with 80% (no interim), and the largest |mean| that can still read `equivalent`: two sessions per
    scene (final) and one (40 sessions)."""
    rows = []
    for row, sd in POWER_SD.items():
        for ns in NOISE_SHARES:
            for design, s in (("two sessions per scene", sd * np.sqrt(1 - ns / 2)), ("40 sessions", sd)):
                se = s / np.sqrt(N)
                rows.append({"row": row, "session_sd": sd, "noise_share": ns if design != "40 sessions" else np.nan, "design": design, "unit_sd": s,
                             "ci_half_width": r.T975[N - 1] * se, "mde80": (r.T975[N - 1] + 0.85) * se,
                             "max_mean_still_equivalent": max(s20.EQUIV - r.T975[N - 1] * se, 0.0)})
    return pd.DataFrame(rows).drop_duplicates(["row", "session_sd", "design", "unit_sd"])


# ---- loading ------------------------------------------------------------------------------------------------------------

def curves(f: pd.DataFrame) -> pd.DataFrame:
    """(workload, seed, batch, chunk, lpips, arm): held-out sessions against their same-seed `full` in REF_EXP."""
    cols = ["workload", "seed", "batch", "chunk", "lpips", "arm"]
    if f.empty:
        return pd.DataFrame(columns=cols)
    tag = {v: k for k, v in TAGS.items()}
    g = f[(f.model == "lingbot") & (f["mode"] == "clean") & (f.ref_policy == FULL) & (f.ref_seed == f.seed)
          & (f.ref.str.split("/").str[0] == REF_EXP) & f.policy.isin(tag)]
    pairs = {k: batch_of(*k) for k in set(zip(g.workload, g.seed))}
    g = g.assign(arm=g.policy.map(tag), batch=[pairs[k] for k in zip(g.workload, g.seed)])
    return g[g.batch.notna()].astype({"batch": int})[cols]


def sessions(f: pd.DataFrame, win: str, batches=(1, 2)) -> pd.DataFrame:
    """Per (workload, seed) of the given batches the mean LPIPS of each arm over the window; sessions with every arm only."""
    t = s21.sessions(f[f.batch.isin(batches)], *WINDOWS[win], ARMS)
    return t.assign(batch=[batch_of(w, s) for w, s in zip(t.workload, t.seed)])


def scenes(t: pd.DataFrame, need: int) -> pd.DataFrame:
    """Per scene the mean over its sessions; scenes with `need` sessions only (the unit of the decision rows)."""
    if t.empty:
        return pd.DataFrame(columns=["workload", "sessions", *ARMS])
    g = t.groupby("workload")
    out = g[list(ARMS)].mean().assign(sessions=g.size()).reset_index()
    return out[out.sessions == need].reset_index(drop=True)


def stage(f: pd.DataFrame) -> str:
    """"final" once every scene has both batches in W, "interim" once every scene has batch 1, else "incomplete"."""
    t = sessions(f, DECISION)
    have = t.groupby("batch").workload.nunique() if len(t) else pd.Series(dtype=int)
    if have.get(1, 0) == N and have.get(2, 0) == N:
        return "final"
    return "interim" if have.get(1, 0) == N else "incomplete"


def futility(f: pd.DataFrame) -> dict:
    """The interim: batch 1's H and T over W; stop if both means are >= 0."""
    t = sessions(f, DECISION, (1,))
    m = {row: float((t[ROWS[row][0]] - t[ROWS[row][1]]).mean()) for row in FUTILE}
    return {"sessions": len(t), **{f"{row}_mean": v for row, v in m.items()}, "stop": bool(all(v >= 0 for v in m.values()))}


# ---- rule ---------------------------------------------------------------------------------------------------------------

def _units(f: pd.DataFrame, win: str, mode: str) -> dict[str, pd.DataFrame]:
    """The tables a contrast is read on: `own` (the decision unit: scene means of both batches at the final, batch 1's sessions
    otherwise), its loops / out-and-back halves, and each batch alone."""
    t = sessions(f, win)
    own = scenes(t, 2) if mode == "final" else scenes(t[t.batch == 1], 1)
    out = {f"{k}": v for k, v in s21.halves(own).items()}
    for b in OFFSETS:
        x = t[t.batch == b]
        if len(x) >= 2 and not (mode != "final" and b == 1):
            out[f"batch{b}"] = x
    return out


def _pooled(f: pd.DataFrame, f25: pd.DataFrame, win: str) -> pd.DataFrame:
    """Scene means over stage 25's session and the held-out ones (descriptive: stage 25 suggested H)."""
    t = sessions(f, win)
    t25 = s25.sessions(f25, win) if len(f25) else pd.DataFrame()
    if t.empty or t25.empty:
        return pd.DataFrame()
    both = pd.concat([t25.assign(w2o=np.nan), t], ignore_index=True)
    g = both.groupby("workload")
    return g[list(ARMS)].mean().assign(sessions=g.size()).reset_index()


def contrast_table(f: pd.DataFrame, mode: str, f25: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every contrast over every window and set; the decision rows (`own`, W) each alone."""
    rows = []
    for win in WINDOWS:
        tables = _units(f, win, mode)
        if f25 is not None and len(f25):
            pooled = _pooled(f, f25, win)
            if len(pooled):
                tables["with_stage25"] = pooled
        for s, t in tables.items():
            for d, (a, b) in list(ROWS.items()) + [(None, x) for x in REPORTED]:
                if s == "with_stage25" and d not in POOLED:
                    continue
                diff = (t[a] - t[b]).dropna()
                if len(diff) < 2:
                    continue
                p = s21.t_p(diff.values)
                read, lo, hi = s21.reading(diff.values, p)
                rows.append({"window": win, "set": s, "row": d or "reported", "contrast": name(a, b),
                             "decides": s == "own" and win == DECISION and d is not None, "units": len(diff),
                             "diff_mean": diff.mean(), "ci_lo": lo, "ci_hi": hi, "sd": diff.std(ddof=1), "p": p,
                             "first_closer": int((diff < 0).sum()), "median": diff.median(), "reading": read})
    return pd.DataFrame(rows)


def _path(half: tuple) -> str:
    return " (path-dependent)" if set(half) == {"shown < 0", "shown > 0"} else ""


def _room(text: str, readings: tuple, no_room: bool) -> str:
    return text + (" (no room)" if no_room and not all(x.startswith("shown") for x in readings) else "")


def rule_verdict(d1: str, half: tuple = (), no_room: bool = False) -> str:
    """D1 = 1+2+30 - sink_window 1+32, on the held-out sessions."""
    out = {"shown < 0": "the spread rule beats sink_window at 33", "shown > 0": "recency wins at 33",
           "equivalent": "no gain at 33"}.get(d1, "not told apart")
    return _room(out, (d1,), no_room) + _path(half)


def window_verdict(h: str, rr: str, half_h: tuple = (), half_r: tuple = (), no_room: bool = False) -> str:
    """H = 1+16+16 - 1+2+30, R = 1+16+16 - sink_window 1+32; first match."""
    if h == "shown > 0":
        out = "1+2+30 beats 1+16+16: the long window costs at 33"
    elif rr == "shown > 0":
        out = "sink_window beats 1+16+16"
    elif h == "shown < 0" and rr == "shown < 0":
        out = "the longest window at no coverage cost beats 1+2+30 and sink_window at 33"
    elif h == "shown < 0":
        out = "1+16+16 beats 1+2+30; against sink_window not shown"
    else:
        out = {"equivalent": "1+16+16 equivalent to 1+2+30 (within ±0.03)"}.get(h, "1+16+16 and 1+2+30 not told apart")
        out += {"shown < 0": "; 1+16+16 beats sink_window", "equivalent": "; 1+16+16 equivalent to sink_window"}.get(rr, "; against sink_window not shown")
    return _room(out, (h, rr), no_room) + (_path(half_h) or _path(half_r))


def tie_verdict(t: str, half: tuple = (), no_room: bool = False) -> str:
    """T = 1+2+30 oldest-tie - 1+2+30 (random ties)."""
    out = {"shown < 0": "ties to the oldest beat random ties: 1+2+30's recent evictions cost",
           "shown > 0": "random ties beat ties to the oldest", "equivalent": "the tie-break doesn't matter at 33 (within ±0.03)"}.get(t, "not told apart")
    return _room(out, (t,), no_room) + _path(half)


# ---- ceiling --------------------------------------------------------------------------------------------------------------

def ceiling_table(full_fid: pd.DataFrame, f: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Exact cross-seed distance over W: a held-out `full` against another 61-chunk `full` of the same scene (stage 23's seed, or the
    other batch), per scene the mean; loops and all 40. With the loops' 1+2+30 level as a share of it."""
    if full_fid.empty:
        return pd.DataFrame()
    g = full_fid[(full_fid.policy == FULL) & (full_fid.ref_policy == FULL) & (full_fid.ref_seed != full_fid.seed)
                 & full_fid.chunk.between(*WINDOWS[DECISION])]
    if g.empty:
        return pd.DataFrame()
    own = _units(f, DECISION, mode).get("own", pd.DataFrame()) if len(f) else pd.DataFrame()
    rows = []
    for (exp, off), x in g.assign(exp=g.ref.str.split("/").str[0], off=g.seed - g.ref_seed).groupby(["exp", "off"]):
        per = x.groupby("workload").lpips.mean()
        for shape, sel in (("all", per.index), ("loops", [w for w in per.index if s20.short(w) == "loops"])):
            cs = per.loc[list(sel)].mean() if len(sel) else np.nan
            lv = (own[own.workload.map(s20.short) == "loops"].w2.mean() if shape == "loops" else own.w2.mean()) if len(own) else np.nan
            rows.append({"window": DECISION, "pair": f"held full - {exp} full, seed offset {off}", "shape": shape, "scenes": len(sel),
                         "cross_seed_lpips": cs, "1+2+30_level": lv, "level_over_cross_seed": lv / cs})
    return pd.DataFrame(rows)


def no_room(ceil: pd.DataFrame) -> bool:
    c = ceil[ceil["shape"] == "loops"] if len(ceil) else ceil
    return bool(len(c) and (c.level_over_cross_seed >= NO_ROOM).any())


# ---- gates ----------------------------------------------------------------------------------------------------------------

def kept_mismatch(t: pd.DataFrame, arm: str, seeds: dict[str, list[int]]) -> tuple[int, int]:
    g, bad, n = t[t.policy == TAGS[arm]], 0, 0
    for (wl, seed), s in g.groupby(["workload", "seed"]):
        if seed not in seeds.get(wl, []):
            bad += 1
            continue
        sim = simulate(CFG[arm], wl, int(seed), int(s.chunk_idx.max()) + 1)
        bad += sum(list(x) != sim[int(c)] for c, x in zip(s.chunk_idx, s.ctx_chunks))
        n += 1
    return n, bad


def checks(f: pd.DataFrame, runs: Path, full_runs: Path, batches: tuple) -> pd.DataFrame:
    """Gates over the batches run: `value` must be <= `limit`, `n` == `n_expected`."""
    rows, seeds, nb = [], held_seeds(batches), len(batches)

    def add(check, n, n_expected, value, limit=0.0):
        rows.append({"check": check, "n": n, "n_expected": n_expected, "value": value, "limit": limit, "ok": bool(n == n_expected and value <= limit)})

    def done(root: Path, keep) -> list[dict]:
        out = []
        for p in sorted(root.rglob("DONE")):
            cfg = json.loads((p.parent / "status.json").read_text())
            seed = int(p.parent.name.removeprefix("clean-seed"))
            if keep(p.parent.parent.parent.name, seed):
                out.append(cfg)
        return out

    in_batches = lambda w, s: s in seeds.get(w, [])
    st = done(full_runs, lambda w, s: in_batches(w, s) or (w, s) == REGRESSION)
    add("full runs complete, 61 chunks (incl. the regression)", len(st), N * nb + 1, sum(x["status"] != "complete" or x["chunks_completed"] != CHUNKS for x in st))
    rel = Path(f"lingbot/{REGRESSION[0]}/{FULL}/clean-seed{REGRESSION[1]}")
    add(f"regression keyframes differing from {STAGE23}'s full, 0-60", *s23._expect(s23._identical(full_runs / rel, full_runs.parent / STAGE23 / rel, CHUNKS - 1), CHUNKS))
    tf = load_traces(full_runs)
    tf = tf[[in_batches(w, s) for w, s in zip(tf.workload, tf.seed)]] if len(tf) else tf
    add("full: chunks not attending to every past chunk", tf.groupby(["workload", "seed"]).ngroups if len(tf) else 0, N * nb,
        sum(list(x) != list(range(int(c))) for c, x in zip(tf.chunk_idx, tf.ctx_chunks)) if len(tf) else 0)
    host = tf["host_kv_bytes"].fillna(0) if "host_kv_bytes" in tf else pd.Series(0, index=tf.index)
    late = tf[tf.chunk_idx >= GPU_CHUNKS] if len(tf) else tf
    add(f"full: chunks >= {GPU_CHUNKS} without host K/V", len(late), N * nb * (CHUNKS - GPU_CHUNKS), int((host[late.index] <= 0).sum()) if len(late) else 0)
    c0 = tf[tf.chunk_idx == 0].mem_alloc_bytes / style.GIB if len(tf) else pd.Series(dtype=float)
    add(f"full sessions starting above {CHUNK0_ALLOC_MAX_GIB} GiB allocated (a leaked session)", len(c0), N * nb, int((c0 > CHUNK0_ALLOC_MAX_GIB).sum()))

    sa = done(runs, in_batches)
    n_arm = len(ARMS) * N * nb
    add("arm runs complete, 61 chunks", len(sa), n_arm, sum(x["status"] != "complete" or x["chunks_completed"] != CHUNKS for x in sa))
    last = FIRST_EVICTION - 1
    for a in ARMS:
        files = differ = 0
        for d in sorted((runs / "lingbot").glob(f"*/{TAGS[a]}/clean-seed*")):
            if not in_batches(d.parent.parent.name, int(d.name.removeprefix("clean-seed"))):
                continue
            n, x = s23._identical(d, full_runs / "lingbot" / d.parent.parent.name / FULL / d.name, last)
            files, differ = files + n, differ + x
        add(f"keyframes of chunks 0-{last} differing from the held-out full, {LABELS[a]}", files, N * nb * FIRST_EVICTION, differ)
    for a in ARMS:
        g = f[(f.arm == a) & (f.chunk <= last)]
        add(f"max LPIPS to full, chunks <= {last}, {LABELS[a]}", len(g), N * nb * FIRST_EVICTION, g.lpips.max() if len(g) else np.inf)
    first = f[f.chunk == FIRST_EVICTION]
    add(f"sessions and arms whose chunk {FIRST_EVICTION} still equals full", len(first), n_arm, int((first.lpips <= 0).sum()))
    t = sessions(f, DECISION, batches)
    add("sessions with all four arms, W", len(t), N * nb, 0)
    add("rows of window W", int(f.chunk.between(*WINDOWS[DECISION]).sum()), n_arm * (WINDOWS[DECISION][1] - WINDOWS[DECISION][0] + 1), 0)
    tr = load_traces(runs)
    tr = tr[[in_batches(w, s) for w, s in zip(tr.workload, tr.seed)]]
    for a in ARMS:
        n, bad = kept_mismatch(tr, a, seeds)
        add(f"chunks whose traced kept set differs from the simulation, {LABELS[a]}", n, N * nb, bad)
    host = tr["host_kv_bytes"].fillna(0) if "host_kv_bytes" in tr else pd.Series(0, index=tr.index)
    add("arm chunks with K/V in host memory", len(tr), n_arm * CHUNKS, int((host > 0).sum()))
    g = tr.groupby(["policy", "workload", "seed"])
    head = (g.gpu_mem_bytes.first() - g.mem_peak_bytes.max()) / style.GIB if "gpu_mem_bytes" in tr else pd.Series(dtype=float)
    add(f"arm runs whose peak comes within {PEAK_HEADROOM_GIB:.0f} GiB of the GPU's memory", len(head), n_arm, int((head < PEAK_HEADROOM_GIB).sum()))
    c0 = tr[tr.chunk_idx == 0].mem_alloc_bytes / style.GIB
    add(f"arm sessions starting above {CHUNK0_ALLOC_MAX_GIB} GiB allocated (a leaked session)", len(c0), n_arm, int((c0 > CHUNK0_ALLOC_MAX_GIB).sum()))
    return pd.DataFrame(rows)


def cost_table(runs: Path, full_runs: Path) -> pd.DataFrame:
    rows = []
    for root, tags in ((full_runs, {"full": FULL}), (runs, TAGS)):
        t = load_traces(root)
        for a, tag in tags.items():
            g = t[(t.policy == tag) & np.array([batch_of(w, s) is not None for w, s in zip(t.workload, t.seed)])] if len(t) else t
            if len(g):
                host = g["host_kv_bytes"].max() / style.GIB if "host_kv_bytes" in g and g.host_kv_bytes.notna().any() else 0.0
                rows.append({"arm": LABELS.get(a, a), "runs": g.groupby(["workload", "seed"]).ngroups,
                             "gpu_kv_gib_last": g[g.chunk_idx == CHUNKS - 1].kv_bytes.mean() / style.GIB, "peak_gib_max": g.mem_peak_bytes.max() / style.GIB,
                             "reserved_gib_max": g.mem_reserved_bytes.max() / style.GIB, "host_kv_gib_max": host,
                             "chunk_s_sum": g.groupby(["workload", "seed"]).t_chunk_ms.sum().mean() / 1e3,
                             "chunk_s_median_38_60": g[g.chunk_idx >= 38].t_chunk_ms.median() / 1e3})
    return pd.DataFrame(rows)


# ---- figure -----------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, mode: str, out: Path) -> Path:
    """Left: each arm - sink_window per chunk over the decision units (95% t band). Right: the W contrasts (decision rows starred)."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
    arms = ("w2", "w16", "w2o")
    colors = dict(zip(arms, style.SERIES))
    g = f if mode == "final" else f[f.batch == 1]
    p = g.pivot_table(index=["chunk", "workload", "seed"], columns="arm", values="lpips").dropna().groupby(["chunk", "workload"]).mean()
    ax = axes[0, 0]
    style.panel_title(ax, f"Arm - sink_window 1+32 per chunk, {N} scenes (95% t band)")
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
    for d, (a, b) in list(ROWS.items()) + [(None, x) for x in REPORTED]:
        for win in (DECISION, "34-47"):
            if (win, name(a, b)) not in c.index:
                continue
            row = c.loc[(win, name(a, b))]
            ax.errorbar(row.diff_mean, y, xerr=[[row.diff_mean - row.ci_lo], [row.ci_hi - row.diff_mean]], fmt="o",
                        color=colors.get(a, TEXT_2), capsize=3, markersize=8 if win == DECISION and d else 5)
            ticks.append((y, f"{d or 'rep.'}: {name(a, b)}, {win}{' *' if win == DECISION and d else ''}"))
            y -= 1
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-s20.EQUIV, s20.EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_xlabel("Δ LPIPS (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[a], linewidth=2) for a in arms]
    return style.finish(fig, f"RQ3 phase B · stage 26: LingBot at 33, held-out sessions ({mode})", handles,
                        [f"{LABELS[a]} - sink_window" for a in arms], out)


# ---- driver -----------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path, full_runs: str = "runs/rq3_lingbot61_held") -> list[Path]:
    runs, full_runs = r._abs(runs), r._abs(full_runs)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, fname: str) -> None:
        if len(df):
            df.to_csv(out / fname, index=False, float_format="%.4f")
            written.append(out / fname)

    save(kept_table(), "kept.csv")
    save(sd_table(), "sd.csv")
    save(power_table(), "power.csv")
    save(mde_table(), "mde.csv")
    f = curves(load_fidelity(runs) if runs.exists() else pd.DataFrame())
    mode = stage(f) if len(f) else "incomplete"
    if mode == "incomplete":
        return written
    fut = futility(f)
    batches = (1, 2) if mode == "final" else (1,)
    full_fid = load_fidelity(full_runs) if full_runs.exists() else pd.DataFrame()
    f25 = s25.curves(load_fidelity(r._abs(STAGE25))) if r._abs(STAGE25).exists() else pd.DataFrame()
    con = contrast_table(f, mode, f25)
    ck, ceil = checks(f, runs, full_runs, batches), ceiling_table(full_fid, f, mode)
    ok = bool(ck.ok.all())
    dec = con[(con["set"] == "own") & con.decides].set_index("row").reading
    halves = {d: tuple(con[(con["set"] == s) & (con.row == d) & (con.window == DECISION)].reading.iloc[0] for s in ("own_loops", "own_oab"))
              for d in ROWS}
    room = no_room(ceil)
    if mode == "interim" and not fut["stop"]:
        verdicts = {k: "interim: continue to batch 2" for k in ("rule_verdict", "window_verdict", "tie_verdict")}
    else:
        tail = " (stopped at 40)" if mode == "interim" else ""
        verdicts = {"rule_verdict": rule_verdict(dec["D1"], halves["D1"], room) + tail,
                    "window_verdict": window_verdict(dec["H"], dec["R"], halves["H"], halves["R"], room) + tail,
                    "tie_verdict": tie_verdict(dec["T"], halves["T"], room) + tail}
    save(pd.DataFrame([{"stage": mode, **fut}]), "interim.csv")
    save(con, "contrast.csv")
    lv = []
    for w in WINDOWS:
        for s, t in _units(f, w, mode).items():
            lv += [{"window": w, "set": s, "arm": LABELS[a], "units": len(t), "lpips_mean": t[a].mean(), "lpips_sd": t[a].std(ddof=1)} for a in ARMS]
    save(pd.DataFrame(lv), "levels.csv")
    save(ceil, "ceiling.csv")
    save(ck, "checks.csv")
    save(cost_table(runs, full_runs), "cost.csv")
    save(pd.DataFrame([{"stage": mode, "gates_ok": ok, **{d: dec[d] for d in ROWS},
                        **{k: (v if ok else "gate failed") for k, v in verdicts.items()}}]), "verdict.csv")
    t = sessions(f, DECISION, batches)
    save(t.assign(shape=t.workload.map(s20.short)).sort_values(["shape", "workload", "batch"]), "scene_values.csv")
    written.append(plot(f, con, mode, out / "lingbot33_held.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot33_held"))
    ap.add_argument("--full-runs", default="runs/rq3_lingbot61_held")
    a = ap.parse_args()
    for p in make(a.root, a.out, a.full_runs):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
