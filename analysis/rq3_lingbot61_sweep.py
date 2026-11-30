"""RQ3 phase B stage 23: LingBot at budget 17 past chunk 37, against the 61-chunk `full` (host-streamed, stage 22).

    python analysis/rq3_lingbot61_sweep.py runs/rq3_lingbot61 --out figures/rq3_lingbot61_sweep
    python scripts/make_figures.py --only rq3_lingbot61_sweep

Four arms with the same 17 past chunks on stage 20's 40 (scene, own seed) sessions: `sink_window` 1+16 and `coverage gap` per scene
1+2+14, 1+8+8, 1+12+4. Outcome: LPIPS to the same-seed `full`, mean over chunks 38-60 per session, t CI over the 40 sessions.

Rule (docs/results/rq3.md, stage 23; fixed before submitting). Three decision rows, Holm over the three: D1 = 1+2+14 - sink_window,
D2 = 1+12+4 - 1+2+14, D3 = 1+8+8 - 1+2+14. Reading per row as stage 21 (`rq3_lingbot17_split.reading`).
  rule verdict (D1): shown < 0 -> the gain persists past chunk 37; shown > 0 -> recency wins late; equivalent -> no gain late; else not
    told apart
  coverage verdict (D2, D3): any shown < 0 -> more recent context helps; both shown > 0 -> coverage matters, already at 8; D2 only ->
    between 8 and 12; D3 only -> inconsistent, no coverage claim; both equivalent -> the window doesn't matter (2-12); else not told apart
  `(path-dependent)`: a row shown in opposite directions on the loops and the out-and-back scenes. `(no room)` on the coverage
    verdict: a non-shown D2 or D3 while the loops' 1+2+14 level is >= 0.9 of their cross-seed distance (ceiling.csv: the smaller of the two).
  `gate failed` if a row of checks.csv is off.

Files: contrast.csv, levels.csv, shares.csv, ceiling.csv, checks.csv, cost.csv, scene_values.csv, verdict.csv, lingbot61_sweep.png. Nothing
before the runs are scored (the pre-run tables are stage 22's, figures/rq3_lingbot61/).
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
import rq3_lingbot61 as s22
import rq3_retention as r
import style
from load import load_fidelity, load_traces
from style import TEXT_2

from simulate_kept import simulate  # s21 put scripts/rq3 on the path

FULL = s20.FULL
ARMS = ("w2", "w8", "w12", "sw17")
TAGS = {a: s22.TAGS[a] for a in ARMS}
LABELS = {a: s22.LABELS[a] for a in ARMS}
CFG = {a: s22.ARMS[a] for a in ARMS}
DECISION = [("w2", "sw17"), ("w12", "w2"), ("w8", "w2")]           # D1, D2, D3
REPORTED = [("w12", "w8"), ("w8", "sw17"), ("w12", "sw17")]
WINDOWS = {"38-60": (38, 60), "38-48": (38, 48), "49-60": (49, 60), "18-37": (18, 37)}
MAIN, (FIRST, LAST) = "38-60", (38, 60)
N, CHUNKS, GPU_CHUNKS = 40, 61, 28
NO_ROOM = 0.9
REPRODUCES = {"full": "rq3_lingbot17", "sw17": "rq3_lingbot17", "w2": "rq3_lingbot17", "w8": "rq3_lingbot17_split"}   # chunks 0-37


def name(a: str, b: str) -> str:
    return f"{LABELS[a]} - {LABELS[b]}"


# ---- loading ------------------------------------------------------------------------------------------------------------

def curves(f: pd.DataFrame, ref_exp: str = "rq3_lingbot61") -> pd.DataFrame:
    """(workload, seed, chunk, lpips, arm) of the arms against the same-seed 61-chunk `full`."""
    if f.empty:
        return pd.DataFrame(columns=["workload", "seed", "chunk", "lpips", "arm"])
    tag = {v: k for k, v in TAGS.items()}
    g = f[(f.model == "lingbot") & (f["mode"] == "clean") & (f.ref_policy == FULL) & (f.ref_seed == f.seed)
          & (f.ref.str.split("/").str[0] == ref_exp) & f.policy.isin(tag)]
    return g.assign(arm=g.policy.map(tag))[["workload", "seed", "chunk", "lpips", "arm"]]


def sessions(f: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    return s21.sessions(f, first, last, ARMS)


# ---- rule ---------------------------------------------------------------------------------------------------------------

def contrast_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for win, (a0, a1) in WINDOWS.items():
        for s, t in s21.halves(sessions(f, a0, a1)).items():
            diffs = {name(a, b): t[a] - t[b] for a, b in DECISION + REPORTED}
            p = {k: s21.t_p(d.values) for k, d in diffs.items()}
            adj = dict(zip([name(*x) for x in DECISION], s21.holm([p[name(*x)] for x in DECISION])))
            for k, d in diffs.items():
                decides = win == MAIN and s == "own" and k in adj
                read, lo, hi = s21.reading(d.values, adj[k] if decides else p[k])
                rows.append({"window": win, "set": s, "contrast": k, "decides": decides, "sessions": len(d), "diff_mean": d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "sd": d.std(ddof=1), "p": p[k], "p_holm": adj[k] if decides else np.nan,
                             "first_closer": int((d < 0).sum()), "median": d.median(), "reading": read})
    return pd.DataFrame(rows)


def _path(half: tuple) -> str:
    return " (path-dependent)" if set(half) == {"shown < 0", "shown > 0"} else ""


def rule_verdict(d1: str, half: tuple = ()) -> str:
    return {"shown < 0": "the gain persists past chunk 37", "shown > 0": "recency wins late",
            "equivalent": "no gain late"}.get(d1, "not told apart") + _path(half)


def coverage_verdict(d2: str, d3: str, half2: tuple = (), half3: tuple = (), no_room: bool = False) -> str:
    rows = {name("w12", "w2"): d2, name("w8", "w2"): d3}
    if "shown < 0" in rows.values():
        out = "more recent context helps: " + ", ".join(k for k, x in rows.items() if x == "shown < 0")
    elif d2 == d3 == "shown > 0":
        out = "coverage matters, already at 8"
    elif d2 == "shown > 0":
        out = "coverage matters between 8 and 12"
    elif d3 == "shown > 0":
        out = "inconsistent, no coverage claim"
    elif d2 == d3 == "equivalent":
        out = "the window doesn't matter (2-12)"
    else:
        out = "not told apart"
    if no_room and not all(x.startswith("shown") for x in (d2, d3)):
        out += " (no room)"
    return out + (_path(half2) or _path(half3))


def shares_table(f: pd.DataFrame) -> pd.DataFrame:
    """D2 and D3 as shares of the gain over `sink_window` (1 = as far as `sink_window`), ratios of the means."""
    rows = []
    for win, (a0, a1) in WINDOWS.items():
        for s, t in s21.halves(sessions(f, a0, a1)).items():
            gain = (t.sw17 - t.w2).mean()
            rows.append({"window": win, "set": s, "gain_1+2+14": gain, **{f"share_{LABELS[a]}": (t[a] - t.w2).mean() / gain for a in ("w8", "w12")}})
    return pd.DataFrame(rows)


def growth(f: pd.DataFrame) -> pd.DataFrame:
    """D1 at 38-60 minus D1 at 18-37 in the same sessions (reported)."""
    k = ["workload", "seed"]
    late, early = (sessions(f, *WINDOWS[w]).set_index(k) for w in (MAIN, "18-37"))
    d = ((late.w2 - late.sw17) - (early.w2 - early.sw17)).dropna()
    lo, hi = r.t_ci(d.values)
    return pd.DataFrame([{"window": "38-60 minus 18-37", "set": "own", "contrast": f"growth of {name('w2', 'sw17')}", "decides": False,
                          "sessions": len(d), "diff_mean": d.mean(), "ci_lo": lo, "ci_hi": hi, "sd": d.std(ddof=1), "p": s21.t_p(d.values),
                          "p_holm": np.nan, "first_closer": int((d < 0).sum()), "median": d.median(),
                          "reading": s21.reading(d.values, s21.t_p(d.values))[0]}])


def levels_table(f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"window": win, "set": s, "arm": LABELS[a], "sessions": len(t), "lpips_mean": t[a].mean(), "lpips_sd": t[a].std(ddof=1)}
                         for win, (a0, a1) in WINDOWS.items() for s, t in s21.halves(sessions(f, a0, a1)).items() for a in ARMS])


def ceiling_table(fid: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Cross-seed distance of the loops at 38-60: own-seed `full` against the seed-0 1+2+14 (rq3_lingbot17) and 1+32 (rq2_sweep)
    sessions of the same scene; the loops' 1+2+14 level as a share of each. Those references truncate, so it's a stand-in."""
    if fid.empty:
        return pd.DataFrame()
    g = fid[(fid.policy == FULL) & (fid.seed != 0) & (fid.ref_seed == 0) & fid.workload.str.startswith("rq2_loop") & fid.chunk.between(FIRST, LAST)]
    t = sessions(f, FIRST, LAST)
    level = t[t.workload.map(s20.short) == "loops"].w2.mean()
    rows = []
    for pol, label in ((TAGS["w2"], "seed-0 1+2+14"), (s20.REF32, "seed-0 1+32")):
        x = g[g.ref_policy == pol].groupby("workload").lpips.mean()
        if len(x):
            rows.append({"against": label, "scenes": len(x), "cross_seed_lpips": x.mean(), "loops_1+2+14_level": level,
                         "level_over_cross_seed": level / x.mean()})
    return pd.DataFrame(rows)


# ---- gates --------------------------------------------------------------------------------------------------------------

def _identical(a: Path, b: Path, last: int) -> tuple[int, int]:
    """(keyframe files of chunks 0..last in run `a`, of those missing in or different from run `b`)."""
    files = differ = 0
    for c in range(last + 1):
        p, q = (d / "keyframes" / f"chunk{c:04d}.png" for d in (a, b))
        if p.exists():
            files += 1
            differ += not q.exists() or p.read_bytes() != q.read_bytes()
    return files, differ


def checks(f: pd.DataFrame, runs: Path) -> pd.DataFrame:
    """Gates: `value` must be <= `limit`, `n` == `n_expected`."""
    rows, seeds, root = [], s21.seeds_map(), runs.parent

    def add(check, n, n_expected, value, limit=0.0):
        rows.append({"check": check, "n": n, "n_expected": n_expected, "value": value, "limit": limit,
                     "ok": bool(n == n_expected and value <= limit)})

    done = sorted(p.parent for p in runs.rglob("DONE"))
    states = [json.loads((d / "status.json").read_text()) for d in done]
    add("runs complete, 61 chunks", len(done), 5 * N, sum(s["status"] != "complete" or s["chunks_completed"] != CHUNKS for s in states))
    for a, exp in REPRODUCES.items():
        files = differ = 0
        for d in sorted((runs / "lingbot").glob(f"*/{TAGS.get(a, FULL)}/clean-seed*")):
            n, x = _identical(d, root / exp / d.relative_to(runs), 37)
            files, differ = files + n, differ + x
        add(f"keyframe files differing from {exp}'s, chunks 0-37, {LABELS.get(a, a)}", files, N * 38, differ)
    rel = Path("lingbot/rq2_loop_72/full/clean-seed19")
    add("keyframe files differing from rq3_lingbot_full61's, full, rq2_loop_72", *_expect(_identical(runs / rel, root / "rq3_lingbot_full61" / rel, 60), 61))
    for a in ARMS:
        g = f[(f.arm == a) & (f.chunk <= 17)]
        add(f"max LPIPS to full, chunks <= 17, {LABELS[a]}", len(g), N * 18, g.lpips.max())
    t = sessions(f, FIRST, LAST)
    add("sessions with all four arms", len(t), N, 0)
    g = f[f.chunk.between(FIRST, LAST)]
    add("rows of the decision window", len(g), N * len(ARMS) * (LAST - FIRST + 1), 0)
    tr = load_traces(runs)
    for a in ARMS:
        n, bad = kept_mismatch(tr, a, seeds)
        add(f"chunks whose traced kept set differs from the simulation, {LABELS[a]}", n, N, bad)
    tf = tr[tr.policy == FULL]
    add("full: chunks not attending to every past chunk", tf.groupby(["workload", "seed"]).ngroups, N,
        sum(list(x) != list(range(int(c))) for c, x in zip(tf.chunk_idx, tf.ctx_chunks)))
    host = tr["host_kv_bytes"].fillna(0) if "host_kv_bytes" in tr else pd.Series(0, index=tr.index)
    add("arm chunks with K/V in host memory", int((tr.policy != FULL).sum()), 4 * N * CHUNKS, int((host[tr.policy != FULL] > 0).sum()))
    late = tr[(tr.policy == FULL) & (tr.chunk_idx >= GPU_CHUNKS)]
    add("full: chunks >= 28 without host K/V", len(late), N * (CHUNKS - GPU_CHUNKS), int((host[late.index] <= 0).sum()))
    return pd.DataFrame(rows)


def _expect(n_value: tuple[int, int], n_expected: int) -> tuple[int, int, int]:
    return n_value[0], n_expected, n_value[1]


def kept_mismatch(t: pd.DataFrame, arm: str, seeds: dict[str, int]) -> tuple[int, int]:
    """(sessions, chunks whose traced kept set differs from the simulation) of `arm` in traces `t`."""
    g, bad, n = t[t.policy == TAGS[arm]], 0, 0
    for (wl, seed), s in g.groupby(["workload", "seed"]):
        if seeds.get(wl) != seed:
            bad += 1
            continue
        sim = simulate(CFG[arm], wl, int(seed), int(s.chunk_idx.max()) + 1)
        bad += sum(list(x) != sim[int(c)] for c, x in zip(s.chunk_idx, s.ctx_chunks))
        n += 1
    return n, bad


def cost_table(runs: Path) -> pd.DataFrame:
    t = load_traces(runs)
    rows = []
    for a, tag in {"full": FULL, **TAGS}.items():
        g = t[t.policy == tag]
        if len(g):
            host = g["host_kv_bytes"].max() / style.GIB if "host_kv_bytes" in g and g.host_kv_bytes.notna().any() else 0.0
            rows.append({"arm": LABELS.get(a, a), "runs": g.groupby(["workload", "seed"]).ngroups, "gpu_kv_gib_last": g[g.chunk_idx == CHUNKS - 1].kv_bytes.mean() / style.GIB,
                         "peak_gib_max": g.mem_peak_bytes.max() / style.GIB, "host_kv_gib_max": host,
                         "chunk_s_sum": g.groupby(["workload", "seed"]).t_chunk_ms.sum().mean() / 1e3, "chunk_s_median_38_60": g[g.chunk_idx >= FIRST].t_chunk_ms.median() / 1e3})
    return pd.DataFrame(rows)


# ---- figure -------------------------------------------------------------------------------------------------------------

def plot(f: pd.DataFrame, con: pd.DataFrame, out: Path) -> Path:
    """Left: each arm - 1+2+14 per chunk over 16-60 (40 sessions, 95% t band). Right: the 38-60 contrasts, all sessions and halves."""
    fig, axes = style.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
    others = ("w8", "w12", "sw17")
    colors = dict(zip(others, style.SERIES))
    ax = axes[0, 0]
    style.panel_title(ax, "Arm - 1+2+14 per chunk, 40 sessions (95% t band)")
    p = f.pivot_table(index=["chunk", "workload", "seed"], columns="arm", values="lpips").dropna()
    for a, col in colors.items():
        d = (p[a] - p.w2).groupby("chunk").agg(["mean", "count", "std"])
        d = d[d.index >= 16]
        h = r.T975[N - 1] * d["std"] / np.sqrt(d["count"])
        ax.plot(d.index, d["mean"], color=col, **style.LINE)
        ax.fill_between(d.index, d["mean"] - h, d["mean"] + h, color=col, alpha=0.12, linewidth=0)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.axvline(FIRST - 0.5, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
    ax.set_xlabel("Chunk (dotted: the decision window starts)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS to `full` (positive = 1+2+14 closer)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    style.panel_title(ax, f"Mean over chunks {MAIN}, 95% t CI (* decides)")
    sets = {"own": ("40 sessions", "o"), "own_loops": ("loops", "s"), "own_oab": ("out-and-back", "^")}
    c = con[con.window == MAIN].set_index(["contrast", "set"])
    ticks, y = [], 0.0
    for a in others:
        k, sign = (name("w2", "sw17"), -1) if a == "sw17" else (name(a, "w2"), 1)   # drawn as arm - 1+2+14
        for s, (lab, mk) in sets.items():
            if (k, s) not in c.index:
                continue
            row = c.loc[(k, s)]
            m, lo, hi = sign * row.diff_mean, *sorted((sign * row.ci_lo, sign * row.ci_hi))
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mk, color=colors[a], capsize=3, markersize=8)
            if row.decides:
                ax.annotate(f"{k}: {row.reading} ({row.first_closer}/{row.sessions} closer)", (m, y), xytext=(0, 9),
                            textcoords="offset points", fontsize=8, color=TEXT_2, ha="center")
            ticks.append((y, f"{LABELS[a]}, {lab}" + (" *" if row.decides else "")))
            y -= 1
        y -= 0.6
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.axvspan(-s20.EQUIV, s20.EQUIV, color=TEXT_2, alpha=0.08, linewidth=0)
    ax.set_ylim(y + 0.4, 0.9)
    ax.set_xlabel("Δ LPIPS, arm - 1+2+14 (band: ±0.03 equivalence)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=colors[a], linewidth=2) for a in others]
    return style.finish(fig, "RQ3 phase B · stage 23: LingBot at 17, chunks 38-60 (reference: 61-chunk `full`, same seed)",
                        handles, [f"{LABELS[a]} - 1+2+14" for a in others], out)


# ---- driver -------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path) -> list[Path]:
    runs = r._abs(runs)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, fname: str) -> None:
        if len(df):
            df.to_csv(out / fname, index=False, float_format="%.4f")
            written.append(out / fname)

    fid = load_fidelity(runs) if runs.exists() else pd.DataFrame()
    f = curves(fid, runs.name)
    t = sessions(f, FIRST, LAST)
    if len(t) < 2:
        return written
    con = pd.concat([contrast_table(f), growth(f)], ignore_index=True)
    ck, ceil = checks(f, runs), ceiling_table(fid, f)
    reads = con[con.window == MAIN].set_index(["contrast", "set"]).reading
    d = {k: reads[name(*x), "own"] for k, x in zip(("D1", "D2", "D3"), DECISION)}
    half = {k: tuple(reads.get((name(*x), s)) for s in ("own_loops", "own_oab")) for k, x in zip(("D1", "D2", "D3"), DECISION)}
    no_room = bool(len(ceil) and ceil.level_over_cross_seed.max() >= NO_ROOM)       # the smaller cross-seed distance
    ok = bool(ck.ok.all())
    save(con, "contrast.csv")
    save(levels_table(f), "levels.csv")
    save(shares_table(f), "shares.csv")
    save(ceil, "ceiling.csv")
    save(ck, "checks.csv")
    save(cost_table(runs), "cost.csv")
    save(pd.DataFrame([{**d, "no_room": no_room, "gates_ok": ok,
                        "rule_verdict": rule_verdict(d["D1"], half["D1"]) if ok else "gate failed",
                        "coverage_verdict": coverage_verdict(d["D2"], d["D3"], half["D2"], half["D3"], no_room) if ok else "gate failed"}]), "verdict.csv")
    save(t.assign(shape=t.workload.map(s20.short)).sort_values(["shape", "workload"]), "scene_values.csv")
    written.append(plot(f, con, out / "lingbot61_sweep.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_lingbot61_sweep"))
    a = ap.parse_args()
    for p in make(a.root, a.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
