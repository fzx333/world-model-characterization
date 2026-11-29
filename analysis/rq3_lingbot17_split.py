"""RQ3 phase B stage 21: the window / k split on LingBot at budget 17, on stage 20's sessions.

    python analysis/rq3_lingbot17_split.py runs/rq3_lingbot17_split --out figures/rq3_lingbot17_split
    python scripts/make_figures.py --only rq3_lingbot17_split

Four arms with the same 17 past chunks: `coverage gap` per scene 1+2+14 and `sink_window` 1+16 (stage 20's runs, `ref_runs`),
1+4+12 and 1+8+8 (`runs`). Same 40 (scene, seed) sessions, same outcome as `rq3_lingbot17.py`: LPIPS to the `full` session of
the same scene and seed, mean over chunks 18-37, t CI over the 40 sessions. The three splits cover history almost equally
(`kept.csv`), so a difference between them is about how much contiguous recent context is held.

Rule (docs/results/rq3.md, stage 21; fixed before submitting). Two decision rows over the 40 sessions: 1+8+8 - 1+2+14 (twice
the linear trend over log2 window 1, 2, 3) and 1+4+12 - 1+2+14. Per row:
  - Holm-adjusted t-test p < 0.05 (two rows): `shown` (its sign); else 95% CI inside +-0.03: `equivalent`; else |mean| >= 0.02
    and >= 80% of sessions on the mean's side: `same direction, not shown`; else `no difference shown`.
  - verdict: any row shown < 0 -> more recent context helps; else any row shown > 0 -> the 2-chunk window holds; else both
    equivalent -> the window doesn't matter (2-8); else not told apart. `(path-dependent)` if a decision row is shown in opposite
    directions on the loops and the out-and-back scenes; `gate failed` if a gate of checks.csv is off.
All other rows (pairs against `sink_window`, 1+8+8 - 1+4+12, curvature, halves, half windows) are reported, with an unadjusted p.

Files: power.csv, mde.csv, kept.csv (pre-run, no new run needed); once the runs are scored: contrast.csv, levels.csv, checks.csv,
cost.csv, scene_values.csv, verdict.csv, lingbot17_split.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rq3_lingbot17 as s20
import style
from load import load_fidelity, load_traces
from style import TEXT, TEXT_2

import rq3_retention as r
from wmh.config import CONFIG_ROOT, PROJECT_ROOT, load_yaml

sys.path.insert(0, str(PROJECT_ROOT / "scripts/rq3"))
from simulate_kept import simulate  # noqa: E402

FULL, SW17 = s20.FULL, s20.SW17
TAGS = {"w2": s20.SPREAD, "w4": "coverage-k12-per_sceneTrue-sink1-spreadgap-window4",
        "w8": "coverage-k8-per_sceneTrue-sink1-spreadgap-window8", "sw17": SW17}
LABELS = {"w2": "1+2+14", "w4": "1+4+12", "w8": "1+8+8", "sw17": "sink_window 1+16"}
WINDOW = {"w2": 2, "w4": 4, "w8": 8, "sw17": 16}
NEW, OLD = ("w4", "w8"), ("w2", "sw17")                          # arms run here / in stage 20
CFG = {a: ({"name": "sink_window", "sink": 1, "window": 16} if a == "sw17" else
           {"name": "coverage", "sink": 1, "window": w, "k": 16 - w, "spread": "gap", "per_scene": True}) for a, w in WINDOW.items()}
DECISION = [("w8", "w2"), ("w4", "w2")]
REPORTED = [("w8", "w4"), ("w2", "sw17"), ("w4", "sw17"), ("w8", "sw17")]
FIRST, LAST, WINDOWS = s20.FIRST, s20.LAST, s20.WINDOWS
EQUIV, MIN_MEAN, SIDE = s20.EQUIV, s20.MIN_MEAN, s20.SIDE
N = 40
STAGE20 = PROJECT_ROOT / "figures/rq3_lingbot17/scene_values.csv"


def seeds_map() -> dict[str, int]:
    """Workload -> own seed, from the stage 20 experiment."""
    exp = load_yaml(CONFIG_ROOT / "experiments/rq3_lingbot17.yaml")
    return {w: s[0] for w, s in next(p["seeds"] for p in exp["policies"] if p["name"] == "full").items()}


# ---- loading ------------------------------------------------------------------------------------------------------------

def own_rows(f: pd.DataFrame, arms, ref_exp: str) -> pd.DataFrame:
    """(workload, seed, chunk, lpips, arm) of own-seed clean LingBot rows against `full` of the same seed in `ref_exp`."""
    if f.empty:
        return pd.DataFrame(columns=["workload", "seed", "chunk", "lpips", "arm"])
    tag = {TAGS[a]: a for a in arms}
    g = f[(f.model == "lingbot") & (f["mode"] == "clean") & (f.ref_policy == FULL) & (f.ref_seed == f.seed) & (f.seed != 0)
          & (f.ref.str.split("/").str[0] == ref_exp) & f.policy.isin(tag)]
    return g.assign(arm=g.policy.map(tag))[["workload", "seed", "chunk", "lpips", "arm"]]


def curves(new: pd.DataFrame, old: pd.DataFrame, ref_exp: str = "rq3_lingbot17") -> pd.DataFrame:
    """The four arms; 1+2+14 and `sink_window` from stage 20's runs (the repeats in `new` stay out)."""
    parts = [x for x in (own_rows(old, OLD, ref_exp), own_rows(new, NEW, ref_exp)) if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else own_rows(pd.DataFrame(), NEW, ref_exp)


def sessions(f: pd.DataFrame, first: int, last: int, arms=tuple(TAGS)) -> pd.DataFrame:
    """Per (workload, seed) the mean LPIPS of each arm over the chunks all sessions have; sessions with every arm only."""
    g = f[f.chunk.between(first, last) & f.arm.isin(arms)]
    if g.empty:
        return pd.DataFrame(columns=["workload", "seed", *arms])
    g = g[g.groupby("chunk").workload.transform("nunique") == g.workload.nunique()]
    t = g.pivot_table(index=["workload", "seed"], columns="arm", values="lpips").reindex(columns=list(arms))
    return t.dropna().reset_index()


def halves(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    s = t.workload.map(s20.short)
    return {k: v for k, v in {"own": t, "own_loops": t[s == "loops"], "own_oab": t[s == "oab"]}.items() if len(v) >= 2}


# ---- rule ---------------------------------------------------------------------------------------------------------------

def t_cdf(t: np.ndarray, df: int) -> np.ndarray:
    """P(|T| < |t|) by numerical integration (no scipy in the analysis env)."""
    x = np.tan(np.linspace(0, np.pi / 2, 20001)[:-1])            # 0 .. inf
    pdf = (1 + x * x / df) ** (-(df + 1) / 2)
    cum = np.r_[0, np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(x))]
    return np.interp(np.abs(t), x, cum / cum[-1])


def t_p(x: np.ndarray) -> float:
    """Two-sided one-sample t-test p of mean 0."""
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return float(1 - t_cdf(x.mean() / se, len(x) - 1)) if se > 0 else (1.0 if x.mean() == 0 else 0.0)


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p values."""
    out, run = [0.0] * len(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def reading(x: np.ndarray, p: float) -> tuple[str, float, float]:
    """(reading, 95% CI) of paired differences x with test p value `p` (adjusted or not). Stage 20's, with p for `shown`."""
    x = np.asarray(x, float)
    lo, hi = r.t_ci(x)
    m = x.mean()
    if p < 0.05:
        return ("shown < 0" if m < 0 else "shown > 0"), lo, hi
    if -EQUIV <= lo and hi <= EQUIV:
        return "equivalent", lo, hi
    if abs(m) >= MIN_MEAN and (np.sign(x) == np.sign(m)).mean() >= SIDE:
        return "same direction, not shown", lo, hi
    return "no difference shown", lo, hi


def verdict(rows: dict[str, str], half_rows: dict[str, tuple] = {}, gates_ok: bool = True) -> str:
    """Verdict from the decision rows' readings; `half_rows`: the loops / out-and-back readings per row."""
    if not gates_ok:
        return "gate failed"
    v = set(rows.values())
    if "shown < 0" in v:
        out = "more recent context helps: " + ", ".join(k for k, x in rows.items() if x == "shown < 0")
    elif "shown > 0" in v:
        out = "the 2-chunk window holds: " + ", ".join(k for k, x in rows.items() if x == "shown > 0") + " farther"
    elif v == {"equivalent"}:
        out = "the window doesn't matter (2-8)"
    else:
        out = "not told apart"
    if any(set(h) == {"shown < 0", "shown > 0"} for h in half_rows.values()):
        out += " (path-dependent)"
    return out


def name(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


def contrast_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for win, (a0, a1) in WINDOWS.items():
        for s, t in halves(sessions(f, a0, a1)).items():
            diffs = {name(a, b): t[a] - t[b] for a, b in DECISION + REPORTED}
            diffs["curvature: 1+4+12 - mean(1+2+14, 1+8+8)"] = t.w4 - (t.w2 + t.w8) / 2
            p = {k: t_p(d.values) for k, d in diffs.items()}
            adj = dict(zip([name(*x) for x in DECISION], holm([p[name(*x)] for x in DECISION])))
            for k, d in diffs.items():
                decides = win == "18-37" and s == "own" and k in adj
                read, lo, hi = reading(d.values, adj[k] if decides else p[k])
                rows.append({"window": win, "set": s, "contrast": k, "decides": decides, "sessions": len(d), "diff_mean": d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "sd": d.std(ddof=1), "p": p[k], "p_holm": adj[k] if decides else np.nan,
                             "first_closer": int((d < 0).sum()), "median": d.median(), "reading": read})
    return pd.DataFrame(rows)


def levels_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for win, (a0, a1) in WINDOWS.items():
        for s, t in halves(sessions(f, a0, a1)).items():
            rows += [{"window": win, "set": s, "arm": LABELS[a], "recent_window": WINDOW[a], "sessions": len(t), "lpips_mean": t[a].mean(),
                      "lpips_sd": t[a].std(ddof=1)} for a in TAGS]
    return pd.DataFrame(rows)


# ---- gates --------------------------------------------------------------------------------------------------------------

def kept_mismatch(t: pd.DataFrame, arm: str, seeds: dict[str, int]) -> tuple[int, int]:
    """(sessions, chunks whose traced kept set differs from the simulation) of `arm`'s own-seed runs in traces `t`."""
    g, bad, n = t[(t.policy == TAGS[arm]) & (t.seed != 0)], 0, 0
    for (wl, seed), s in g.groupby(["workload", "seed"]):
        if seeds.get(wl) != seed:
            bad += 1                                               # a session with a seed that isn't the scene's
            continue
        sim = simulate(CFG[arm], wl, int(seed), int(s.chunk_idx.max()) + 1)
        bad += sum(list(x) != sim[int(c)] for c, x in zip(s.chunk_idx, s.ctx_chunks))
        n += 1
    return n, bad


def checks(new: pd.DataFrame, old: pd.DataFrame, f: pd.DataFrame, runs: Path, ref_runs: Path) -> pd.DataFrame:
    """Gates: `value` must be <= `limit`, `n` == `n_expected`."""
    rows, seeds = [], seeds_map()

    def add(check, n, n_expected, value, limit=0.0):
        rows.append({"check": check, "n": n, "n_expected": n_expected, "value": value, "limit": limit,
                     "ok": bool(n == n_expected and value <= limit)})

    for a in TAGS:
        g = f[(f.arm == a) & (f.chunk <= 17)]
        add(f"max LPIPS to full, chunks <= 17, {LABELS[a]}", len(g), N * 18, g.lpips.max())
    add("sessions with all four arms", len(sessions(f, FIRST, LAST)), N, 0)
    tn, to = load_traces(runs), load_traces(ref_runs)
    for a in NEW + OLD:
        n, bad = kept_mismatch(tn if a in NEW else to, a, seeds)
        add(f"chunks whose traced kept set differs from the simulation, {LABELS[a]}", n, N, bad)
    n, bad = kept_mismatch(tn, "w2", seeds)
    add("chunks whose traced kept set differs from the simulation, repeated 1+2+14", n, 2, bad)
    rep = own_rows(new, ["w2"], ref_runs.name).merge(own_rows(old, ["w2"], ref_runs.name), on=["workload", "seed", "chunk"])
    add("max |LPIPS - stage 20's|, repeated 1+2+14", len(rep), 2 * 38, (rep.lpips_x - rep.lpips_y).abs().max())
    files = differ = 0
    for d in sorted((runs / "lingbot").glob(f"*/{TAGS['w2']}/clean-seed*")):
        for p in sorted((d / "keyframes").glob("*.png")):
            files += 1
            q = ref_runs / p.relative_to(runs)
            differ += not q.exists() or p.read_bytes() != q.read_bytes()
    add("keyframe files that differ from stage 20's, repeated 1+2+14", files, 2 * 38, differ)
    if STAGE20.exists():      # stage 20's own table (4 decimals) against what this script reads from its runs
        o = pd.read_csv(STAGE20)
        m = sessions(f, FIRST, LAST, OLD).merge(o[o["set"] == "own"], on=["workload", "seed"])
        add("max |session mean - stage 20's scene_values.csv|, both old arms", len(m), N,
            float(np.max([(m.w2 - m.spread).abs().max(), (m.sw17_x - m.sw17_y).abs().max()])), 5.1e-5)
    return pd.DataFrame(rows)


def cost_table(runs: Path, ref_runs: Path) -> pd.DataFrame:
    """KV bytes, peak memory, chunk time of the own-seed runs (chunks 2-37)."""
    t = pd.concat([x for x in (load_traces(ref_runs), load_traces(runs)) if len(x)], ignore_index=True)
    t = t[(t.model == "lingbot") & (t.seed != 0) & ~((t.experiment == runs.name) & (t.policy == TAGS["w2"]))]   # not the repeats
    rows = []
    for a, tag in {**TAGS, "full": FULL}.items():
        g = t[t.policy == tag]
        if len(g):
            rows.append({"arm": LABELS.get(a, a), "runs": g.groupby(["workload", "seed"]).ngroups,
                         "kv_gib_last": g[g.chunk_idx == g.chunk_idx.max()].kv_bytes.mean() / style.GIB,
                         "peak_gib_max": g.mem_peak_bytes.max() / style.GIB, "chunk_ms_median": g[g.chunk_idx >= 2].t_chunk_ms.median(),
                         "chunk_ms_last10": g[g.chunk_idx >= 28].t_chunk_ms.median()})
    return pd.DataFrame(rows)


# ---- pre-run: kept sets, power ------------------------------------------------------------------------------------------

def kept_table() -> pd.DataFrame:
    """Simulated kept sets, chunks 18-37, the 40 sessions: coverage, contiguous recent run, overlap with 1+2+14's set."""
    seeds = seeds_map()
    hist = {a: {w: simulate(CFG[a], w, s, LAST + 1) for w, s in seeds.items()} for a in TAGS}
    rows = []
    for a, h in hist.items():
        cov, run, young, same, scene_cov = [], [], [], [], []
        for w, hh in h.items():
            c0 = len(cov)
            for c in range(FIRST, LAST + 1):
                kept = set(hh[c])
                cov.append(np.abs(np.arange(c)[:, None] - np.asarray(hh[c])[None]).min(1).mean())
                n = 0
                while c - 1 - n in kept:
                    n += 1
                run.append(n)
                ages = [c - j for j in kept if j != 0 and j < c - WINDOW[a]]
                young.append(min(ages) if ages else np.nan)
                same.append(len(kept & set(hist["w2"][w][c])))
            scene_cov.append(np.mean(cov[c0:]))
        rows.append({"arm": LABELS[a], "recent_window": WINDOW[a], "dist_to_kept_mean": np.mean(cov), "dist_lo": min(scene_cov),
                     "dist_hi": max(scene_cov), "dist_at_37": np.mean(cov[LAST - FIRST::LAST - FIRST + 1]),
                     "contiguous_recent_mean": np.mean(run), "youngest_k_age_median": np.nanmedian(young) if a != "sw17" else np.nan,
                     "kept_shared_with_1+2+14": np.mean(same), "distinct_sets_at_37": len({tuple(x[LAST]) for x in h.values()})})
    return pd.DataFrame(rows)


def session_sds(t20: pd.DataFrame) -> dict[str, float]:
    """Candidate SDs of a split - split session contrast, from stage 20's table (scene_values.csv) and Matrix-Game:
    noise of two arms of one session (loops, own seed vs seed 0: the two arms' session noise and its correlation), stage 20's
    own contrast SD, and Matrix-Game's 1+8+8 - 1+2+14, same window, 20 out-and-back scenes (0.029; 0.030 for 1+4+12)."""
    o, z = (t20[t20["set"] == s].set_index("workload")[["spread", "sw17"]] for s in ("own", "seed0"))
    d = (o - z).dropna() / np.sqrt(2)
    rho, spread = float(d.corr().iloc[0, 1]), float(d.spread.std(ddof=1))
    return {"Matrix-Game splits (optimistic)": 0.030,
            "LingBot session noise, two spread arms": spread * np.sqrt(2 * (1 - rho)),
            "LingBot stage 20 contrast (spread - sw17)": float(t20[t20["set"] == "own"].d.std(ddof=1))}


def power_table(sds: dict[str, float], draws: int = 20000) -> pd.DataFrame:
    """P(reading) of the two decision rows for true (1+8+8 - 1+2+14, 1+4+12 - 1+2+14), 40 sessions, three arms with iid session
    noise sd / sqrt 2 each (the rows share 1+2+14)."""
    t95, t975 = r.T975[N - 1], 2.331                              # df 39; 2.331 = t(0.9875), Holm's first step
    truths = {"none": (0.0, 0.0), "Matrix-Game's, absolute": (0.021, 0.006), "Matrix-Game's, scaled to LingBot's level": (0.033, 0.009),
              "+0.05 / +0.02": (0.05, 0.02), "-0.02 / -0.01": (-0.02, -0.01), "-0.03 / -0.03": (-0.03, -0.03),
              "-0.05 / -0.05": (-0.05, -0.05)}
    rows = []
    for src, sd in sds.items():
        for label, eff in truths.items():
            e = np.random.default_rng(0).normal(0, sd / np.sqrt(2), (draws, N, 3))
            d = e[:, :, 1:] - e[:, :, :1] + np.asarray(eff)
            m, se = d.mean(1), d.std(1, ddof=1) / np.sqrt(N)
            t = np.abs(m / se)
            big = t.argmax(1)
            first = t.max(1) > t975
            shown = np.zeros_like(t, bool)
            shown[np.arange(draws), big] = first
            shown[np.arange(draws), 1 - big] = first & (t.min(1) > t95)
            eq = ~shown & (np.abs(m) + t95 * se <= EQUIV)
            neg, pos = (shown & (m < 0)).any(1), (shown & (m > 0)).any(1)
            rows.append({"session_sd_from": src, "session_sd": sd, "truth": label, "true_w8": eff[0], "true_w4": eff[1],
                         "p_w8_shown": shown[:, 0].mean(), "p_w4_shown": shown[:, 1].mean(), "p_w8_equivalent": eq[:, 0].mean(),
                         "p_w4_equivalent": eq[:, 1].mean(), "v_recent_helps": neg.mean(), "v_window2_holds": (pos & ~neg).mean(),
                         "v_doesnt_matter": (eq.all(1)).mean(), "v_not_told_apart": (~shown.any(1) & ~eq.all(1)).mean()})
    return pd.DataFrame(rows)


def mde_table(sds: dict[str, float]) -> pd.DataFrame:
    """Smallest true mean detected with 80 / 90% at 40 sessions (one row, 95% CI; and at Holm's first step), and the half-width."""
    rows = []
    for src, sd in sds.items():
        se = sd / np.sqrt(N)
        rows.append({"session_sd_from": src, "session_sd": sd, "ci_half_width": r.T975[N - 1] * se,
                     **{f"mde{p}_{k}": (q + z) * se for p, z in ((80, 0.85), (90, 1.30)) for k, q in (("95", r.T975[N - 1]), ("holm", 2.331))},
                     "max_mean_still_equivalent": max(EQUIV - r.T975[N - 1] * se, 0.0)})
    return pd.DataFrame(rows)


# ---- figure -------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, out: Path) -> Path:
    """Left: each arm - 1+2+14 per chunk (40 sessions, 95% t band). Right: the 18-37 contrasts, all sessions and halves."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
    colors = dict(zip(("w4", "w8", "sw17"), style.SERIES))
    ax = axes[0, 0]
    style.panel_title(ax, "Arm - 1+2+14 per chunk, 40 sessions (95% t band)")
    p = f.pivot_table(index=["chunk", "workload", "seed"], columns="arm", values="lpips").dropna()
    for a, col in colors.items():
        d = (p[a] - p.w2).groupby("chunk").agg(["mean", "count", "std"])
        d = d[d.index >= FIRST - 2]
        h = r.T975[N - 1] * d["std"] / np.sqrt(d["count"])
        ax.plot(d.index, d["mean"], color=col, **style.LINE)
        ax.fill_between(d.index, d["mean"] - h, d["mean"] + h, color=col, alpha=0.12, linewidth=0)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS to `full` (positive = 1+2+14 closer)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    style.panel_title(ax, f"Mean over chunks {FIRST}-{LAST}, 95% t CI (* decides)")
    sets = {"own": ("40 sessions", "o"), "own_loops": ("loops", "s"), "own_oab": ("out-and-back", "^")}
    c = con[con.window == f"{FIRST}-{LAST}"].set_index(["contrast", "set"])
    ticks, y = [], 0.0
    for a in ("w4", "w8", "sw17"):
        k = name(a, "w2") if a != "sw17" else name("w2", "sw17")
        sign = -1 if a == "sw17" else 1                            # drawn as arm - 1+2+14, like the left panel
        for s, (lab, mk) in sets.items():
            if (k, s) not in c.index:
                continue
            row = c.loc[(k, s)]
            m, lo, hi = sign * row.diff_mean, *sorted((sign * row.ci_lo, sign * row.ci_hi))
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mk, color=colors[a], capsize=3, markersize=8)
            if row.decides:
                ax.annotate(f"{row.reading} ({row.first_closer}/{row.sessions} closer)", (m, y), xytext=(0, 9),
                            textcoords="offset points", fontsize=8, color=TEXT_2, ha="center")
            ticks.append((y, f"{LABELS[a]}, {lab}" + (" *" if row.decides else "")))
            y -= 1
        y -= 0.6
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-EQUIV, EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_ylim(y + 0.4, 0.9)
    ax.set_xlabel("Δ LPIPS, arm - 1+2+14 (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[a], linewidth=2) for a in colors]
    return style.finish(fig, "RQ3 phase B · stage 21: the window / k split at 17, LingBot (reference: `full`, same seed)",
                        handles, [f"{LABELS[a]} - 1+2+14" for a in colors], out)


# ---- driver -------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path, ref_runs: str = "runs/rq3_lingbot17") -> list[Path]:
    runs, ref = r._abs(runs), r._abs(ref_runs)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, fname: str) -> None:
        if len(df):
            df.to_csv(out / fname, index=False, float_format="%.4f")
            written.append(out / fname)

    if STAGE20.exists():
        sds = session_sds(pd.read_csv(STAGE20))
        save(power_table(sds), "power.csv")
        save(mde_table(sds), "mde.csv")
    save(kept_table(), "kept.csv")
    new = load_fidelity(runs) if runs.exists() else pd.DataFrame()
    old = load_fidelity(ref) if ref.exists() else pd.DataFrame()
    f = curves(new, old, ref.name)
    if len(sessions(f, FIRST, LAST)) < 2:
        return written                                             # pre-run: power, mde, kept only
    con = contrast_table(f)
    ck = checks(new, old, f, runs, ref)
    main_rows = con[con.window == f"{FIRST}-{LAST}"].set_index(["contrast", "set"]).reading
    rows = {name(*x): main_rows[name(*x), "own"] for x in DECISION}
    half = {k: tuple(main_rows.get((k, s)) for s in ("own_loops", "own_oab")) for k in rows}
    ok = bool(ck.ok.all())
    save(con, "contrast.csv")
    save(levels_table(f), "levels.csv")
    save(ck, "checks.csv")
    save(cost_table(runs, ref), "cost.csv")
    save(pd.DataFrame([{**rows, "gates_ok": ok, "verdict": verdict(rows, half, ok)}]), "verdict.csv")
    t = sessions(f, FIRST, LAST)
    save(t.assign(shape=t.workload.map(s20.short)).sort_values(["shape", "workload"]), "scene_values.csv")
    written.append(plot(f, con, out / "lingbot17_split.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot17_split"))
    ap.add_argument("--ref-runs", default="runs/rq3_lingbot17")
    a = ap.parse_args()
    for p in make(a.root, a.out, ref_runs=a.ref_runs):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
