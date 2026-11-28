"""RQ3 phase B stage 19: the blind test of the stage 18 fidelity models at budget 25 (Matrix-Game).

    python analysis/rq3_blind25.py runs/rq3_retention --out figures/rq3_blind25
    python scripts/make_figures.py --only rq3_blind25

Two cells per set, `coverage gap` per scene 1+2+22 and 1+8+16, against what stage 18 committed for them before any run at 25:
`log2 cov + log2 B` (the selected model) vs `k + log2 B` (the per-set best on the out-and-back scenes). The predictions come
from `figures/rq3_fidelity_model/prospective.csv`, whose hash is checked (`rq3_fidelity_model.FROZEN_SHA`); nothing here
refits or changes them. Two things were added in the stage 19 pre-run commit, and are labelled so (`source` = "added"):
  - `k + log2 B` on the loops, which the file doesn't have (its per-set best there is the selected model): stage 18's own
    recipe (least squares on all 30 loop cells of cells.csv), `ADDED`.
  - `interp`, a reported baseline: the same-window split at 17 and 33, interpolated in log2 B (`ADDED` too).

Decision sets: `oab15` (15 out-and-back scenes, chunks 141-240, t CI; the predictions are for these 15, not for the 20) and
`loops` (20 loops, chunks 45-60, bootstrap CI). Contrast: 1+2+22 - 1+8+16, per scene. On oab15 the contrast is read on the mean
of seeds 0 and 1 (`power.csv`: one seed is too weak), seed 0 alone is reported and must not point at the other model; levels
are seed 0, as the predictions are. `oab20` (with the 5 older scenes, seed 0) is reported only.

Rule (docs/results/rq3.md, stage 19; fixed before submitting). Per set:
  - the contrast's CI contains the prediction of one model, both or neither: reading `cov` / `k` / `both` / `neither`;
  - level: the RMSE over the two cells of observed - predicted <= 0.04 (stage 18's S1);
  - a model passes the blind test on a set if the reading names only it and its level RMSE is within 0.04; `both`: not told
    apart; `neither`; contrast-only (named by the CI, level fails). If seed 0 alone names the other model: `seeds disagree`.

Files: power.csv (probability of telling the two models apart, from the scene scatter of the 17 and 33 splits; the pre-run
check, so it needs no run at 25), and, once the runs are scored: levels.csv, contrast.csv, verdict.csv, scene_values.csv,
blind25.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from style import TEXT, TEXT_2

import rq3_fidelity_model as fm
import rq3_retention as r

BUDGET = 25
CELLS = {"1+2+22": "gap_scene_k22", "1+8+16": "gap_scene_k16"}
PAIR = ("1+2+22", "1+8+16")      # contrast = first - second
COV, K, INTERP = "log2 cov + log2 B", "k + log2 B", "interp"
MODELS = (COV, K)
# committed columns: which models the frozen file carries on each set
COMMITTED = {"oab15": {COV: "pred", K: "pred_setbest"}, "loops": {COV: "pred"}}
# added in the stage 19 pre-run commit, before any run at 25 (`prediction_recipe` recomputes them from cells.csv)
ADDED = {"loops": {K: {"1+2+22": 0.1500, "1+8+16": 0.1963}, INTERP: {"1+2+22": 0.1410, "1+8+16": 0.1684}},
         "oab15": {INTERP: {"1+2+22": 0.2642, "1+8+16": 0.3106}}}
SCENES = {"oab15": 15, "loops": 20, "oab5": 5}
DECISION = ("oab15", "loops")
SEEDS = {"oab15": (0, 1), "loops": (0,), "oab5": (0,)}
LEVEL_TOL = fm.LEVEL_TOL
TARGET_POWER = 0.8
NOISE_SHARE = 0.56    # stage 16, seed-noise share of a split-vs-split difference at 9: 0.56-1.00 (the low end: the smaller gain)
# the same-window splits used for the scene scatter and the `interp` baseline. 1+2+14 doesn't exist on the loops (stage 13
# ran 1+4+12, 1+1+15 there), so the loops' 17 uses 1+4+12 for window 2
SCATTER = {"oab15": {17: ("gap_scene_k14", "gap_scene"), 33: ("gap_scene_k30", "gap_scene_k24")},
           "loops": {17: ("gap_scene_k12", "gap_scene"), 33: ("gap_scene_k30", "gap_scene_k24")}}
SHORT_SET = {"oab15": "out-and-back, 15 scenes", "loops": "loops, 20 scenes", "oab20": "out-and-back, 20 scenes"}


# ---- predictions ------------------------------------------------------------------------------------------------------

def frozen_predictions() -> pd.DataFrame:
    """Long table (set, cell, model, pred, source) of the committed file (hash checked) and `ADDED`."""
    if not fm.FROZEN.exists() or fm.sha256(fm.FROZEN) != fm.FROZEN_SHA:
        raise RuntimeError(f"{fm.FROZEN} is not the committed prospective.csv; restore it: git checkout 89bcdfc -- "
                           f"{fm.FROZEN.name}")
    p = pd.read_csv(fm.FROZEN)
    rows = []
    for s, cols in COMMITTED.items():
        assert (p[(p["set"] == s) & (p.budget == BUDGET)].setbest == ("k+B" if s == "oab15" else "logcov+B")).all()
        for cell in CELLS:
            row = p[(p["set"] == s) & (p.kind == f"gap {BUDGET} = {cell}")].iloc[0]
            for model, col in cols.items():
                rows.append({"set": s, "cell": cell, "model": model, "pred": row[col], "source": "committed"})
    for s, models in ADDED.items():
        for model, cells in models.items():
            rows += [{"set": s, "cell": c, "model": model, "pred": v, "source": "added"} for c, v in cells.items()]
    return pd.DataFrame(rows)


def prediction_recipe(cells: pd.DataFrame) -> dict:
    """`ADDED` from stage 18's cells.csv (all cells of a set, as `pred` was)."""
    out = {}
    for s in DECISION:
        c = cells[(cells["set"] == s)]
        by = c.set_index(["kind", "budget"]).y
        for cell in CELLS:
            w, k = (int(x) for x in cell.split("+")[1:])
            col = 0 if w == 2 else 1
            lo, hi = (by[(SCATTER[s][b][col], b)] for b in (17, 33))
            f = (np.log2(BUDGET) - np.log2(17)) / (np.log2(33) - np.log2(17))
            out.setdefault((s, INTERP), {})[cell] = lo + f * (hi - lo)
            if s == "loops":
                beta = fm.fit(c, fm.MODELS["k+B"])
                out.setdefault((s, K), {})[cell] = float(beta @ [1, k, np.log2(BUDGET)])
    return out


# ---- observations -------------------------------------------------------------------------------------------------------

def scene_values(runs: Path, oab: Path, base: Path, want: dict[float, tuple]) -> pd.DataFrame:
    """(set, workload, seed, kind, budget, y): per scene and seed the mean LPIPS to the same-seed `full` session over the
    set's window, of the kinds wanted per budget (`want[b]`). Sets or seeds whose runs are incomplete are left out."""
    parts = []
    for s, cfg in fm.SETS.items():
        src = runs if cfg["runs"] == "runs" else oab
        f, _ = fm.fidelity(src, base if cfg["baseline"] else None, cfg["prefix"], SEEDS[s])
        f = f[(f.chunk >= cfg["late"]) & pd.Series([k in want.get(b, ()) for k, b in zip(f.kind, f.budget)], index=f.index)]
        for seed, g in f.groupby("seed"):
            g = r.common_chunks(r.complete_policies(g, [int(seed)]))
            g = g[g.groupby(["kind", "budget"]).workload.transform("nunique") == SCENES[s]]
            if len(g):
                y = g.groupby(["workload", "seed", "kind", "budget"]).lpips.mean().rename("y").reset_index()
                parts.append(y.assign(set=s))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["workload", "seed", "kind", "budget", "y", "set"])


def at25(v: pd.DataFrame) -> pd.DataFrame:
    """The budget-25 rows with their cell name."""
    v = v[v.budget == BUDGET]
    return v.assign(cell=v.kind.map({k: c for c, k in CELLS.items()}))


def per_scene(v: pd.DataFrame, s: str, seeds: tuple) -> pd.DataFrame | None:
    """Scene x cell values of set `s` (`oab20` = oab15 + oab5, seed 0), averaged over `seeds`; None if any is missing."""
    d = v[v["set"].isin(["oab15", "oab5"] if s == "oab20" else [s]) & v.seed.isin(seeds)]
    p = d.groupby(["workload", "cell"]).y.agg(["mean", "size"])
    want = SCENES["oab15"] + SCENES["oab5"] if s == "oab20" else SCENES[s]
    t = p["mean"].unstack("cell")
    return t if len(t) == want and set(CELLS) <= set(t.columns) and (p["size"] == len(seeds)).all() and t.notna().all(None) else None


# ---- rule ---------------------------------------------------------------------------------------------------------------

def reading(lo: float, hi: float, preds: dict[str, float]) -> str:
    """Which of the models' contrast predictions the CI contains: cov / k / both / neither."""
    names = {COV: "cov", K: "k"}
    inside = [names[m] for m in MODELS if lo <= preds[m] <= hi]
    return {0: "neither", 2: "both"}.get(len(inside), inside[0] if inside else "neither")


def verdict(read: str, read0: str, level_ok: dict[str, bool]) -> str:
    """The set's verdict: `read` on the decision seeds, `read0` on seed 0 alone, `level_ok` per model (seed 0)."""
    if {read, read0} == {"cov", "k"}:
        return "seeds disagree"
    if read in ("neither", "both"):
        return {"neither": "neither", "both": "not told apart"}[read]
    model = COV if read == "cov" else K
    return f"{model}: passes" if level_ok[model] else f"{model}: contrast only"


def tables(v: pd.DataFrame, preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """levels, contrast and verdict tables of the complete sets."""
    pr = preds.set_index(["set", "cell", "model"])
    levels, contrast, verdicts = [], [], []
    for s in ("oab15", "loops", "oab20"):
        rows = {}
        for seeds in [(0,), (0, 1)] if s == "oab15" else [(0,)]:
            t = per_scene(v, s, seeds)
            if t is None:
                continue
            d = (t[PAIR[0]] - t[PAIR[1]]).values
            ci = "boot" if s == "loops" else "t"
            lo, hi = r.interval(d, ci)
            label = "+".join(map(str, seeds))
            ref = "oab15" if s == "oab20" else s    # the 20 have no predictions of their own
            pc = {m: pr.pred[(ref, PAIR[0], m)] - pr.pred[(ref, PAIR[1], m)] for m in MODELS}
            ip = pr.pred[(ref, PAIR[0], INTERP)] - pr.pred[(ref, PAIR[1], INTERP)]
            rows[label] = reading(lo, hi, pc)
            contrast.append({"set": s, "seeds": label, "scenes": len(d), "obs": d.mean(), "ci_lo": lo, "ci_hi": hi,
                             "a_closer": int((d < 0).sum()), "sd": d.std(ddof=1), "pred_cov": pc[COV], "pred_k": pc[K],
                             "pred_interp": ip, "reading": rows[label]})
            for m in (*MODELS, INTERP):
                errs = {c: t[c].mean() - pr.pred[(ref, c, m)] for c in CELLS}
                rmse = fm.rmse(list(errs.values()))
                levels += [{"set": s, "seeds": label, "cell": c, "model": m, "source": pr.source[(ref, c, m)], "pred":
                            pr.pred[(ref, c, m)], "obs": t[c].mean(), "obs_sd": t[c].std(ddof=1), "err": errs[c],
                            "rmse_2cells": rmse, "ok": rmse <= LEVEL_TOL} for c in CELLS]
        if s in DECISION:
            dec = "0+1" if s == "oab15" else "0"
            if dec in rows:
                lv = {x["model"]: x["ok"] for x in levels if x["set"] == s and x["seeds"] == "0"}
                verdicts.append({"set": s, "decision_seeds": dec, "reading": rows[dec], "reading_seed0": rows["0"],
                                 "level_ok_cov": lv[COV], "level_ok_k": lv[K],
                                 "verdict": verdict(rows[dec], rows["0"], lv)})
    return {"levels": pd.DataFrame(levels), "contrast": pd.DataFrame(contrast), "verdict": pd.DataFrame(verdicts)}


# ---- power --------------------------------------------------------------------------------------------------------------

def power(sd: float, n: int, gap: float, draws: int = 40000, seed: int = 0) -> dict[str, float]:
    """If the true contrast is one model's prediction and the other is `gap` away (normal scene scatter `sd`, t CI over n
    scenes): probability the CI names only the true model, contains both, neither, or only the wrong one."""
    x = np.random.default_rng(seed).normal(0, sd, (draws, n))
    m = x.mean(1)
    h = r.T975[n - 1] * x.std(1, ddof=1) / np.sqrt(n)
    a, b = np.abs(m) <= h, np.abs(m - gap) <= h
    return {"p_told_apart": float((a & ~b).mean()), "p_both": float((a & b).mean()), "p_neither": float((~a & ~b).mean()),
            "p_wrong": float((~a & b).mean())}


def power_table(pre: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Per decision set: the scene SD of the same-window contrast at 17 and 33, its log2-budget interpolation at 25 (`interp`),
    and the probability of telling the models apart with one seed or (oab15) two, `NOISE_SHARE` of the variance being
    seed noise. `pre`: the 17 / 33 cells."""
    pr = preds.set_index(["set", "cell", "model"]).pred
    rows = []
    f = (np.log2(BUDGET) - np.log2(17)) / (np.log2(33) - np.log2(17))
    for s in DECISION:
        gap = abs((pr[(s, PAIR[0], COV)] - pr[(s, PAIR[1], COV)]) - (pr[(s, PAIR[0], K)] - pr[(s, PAIR[1], K)]))
        piv = pre[(pre["set"] == s) & (pre.seed == 0)].pivot_table(index="workload", columns=["kind", "budget"], values="y")
        sd = {b: float((piv[(a, b)] - piv[(c, b)]).std(ddof=1)) for b, (a, c) in SCATTER[s].items()}
        sd["interp"] = sd[17] ** (1 - f) * sd[33] ** f
        for label, v in (("17", sd[17]), ("interp 25", sd["interp"]), ("33", sd[33])):
            for seeds in (1, 2) if s == "oab15" else (1,):
                x = v if seeds == 1 else v * np.sqrt(1 - NOISE_SHARE / 2)
                rows.append({"set": s, "sd_from": label, "scene_sd": v, "seeds": seeds, "sd": x, "scenes": SCENES[s],
                             "gap": gap, **power(x, SCENES[s], gap)})
    out = pd.DataFrame(rows)
    out["enough"] = out.p_told_apart >= TARGET_POWER
    return out


# ---- figure -------------------------------------------------------------------------------------------------------------

def plot(tab: dict[str, pd.DataFrame], preds: pd.DataFrame, out: Path) -> Path:
    """Row 1: the observed contrast (CI) against the models' predictions. Row 2: the levels of the two cells."""
    fig, axes = style.subplots(2, 2, figsize=(13, 8.4), squeeze=False)
    colors = {COV: style.SERIES[0], K: style.SERIES[1], INTERP: style.SERIES[2]}
    for j, s in enumerate(DECISION):
        c = tab["contrast"][tab["contrast"]["set"].isin([s, "oab20"] if s == "oab15" else [s])]
        ax = axes[0, j]
        style.panel_title(ax, f"{SHORT_SET[s]} · contrast 1+2+22 - 1+8+16 at 25")
        y = np.arange(len(c))[::-1]
        for (m, col), key in zip(colors.items(), ("pred_cov", "pred_k", "pred_interp")):
            ax.axvline(c[key].iloc[0], color=col, linewidth=2, linestyle=(0, (4, 2)))
        ax.errorbar(c.obs, y, xerr=[c.obs - c.ci_lo, c.ci_hi - c.obs], fmt="o", color=TEXT, capsize=4, markersize=7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{'20 scenes' if a == 'oab20' else SHORT_SET[a].split(', ')[1]}\nseed {b}"
                            for a, b in zip(c["set"], c.seeds)], fontsize=8)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_ylim(-0.6, len(c) - 0.4)
        ax.set_xlabel("Δ LPIPS (95% CI; negative = 1+2+22 closer)", fontsize=9, color=TEXT_2)
        ax = axes[1, j]
        style.panel_title(ax, f"{SHORT_SET[s]} · LPIPS to the full-history session, seed 0")
        lv = tab["levels"][(tab["levels"]["set"] == s) & (tab["levels"].seeds == "0")]
        x = np.arange(len(CELLS))
        for m, col in colors.items():
            ax.plot(x + {COV: -0.12, K: 0, INTERP: 0.12}[m], lv[lv.model == m].pred, "D", color=col, markersize=8, linestyle="none")
        obs = lv[lv.model == COV]
        ax.errorbar(x, obs.obs, yerr=LEVEL_TOL, fmt="o", color=TEXT, markersize=8, capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(list(CELLS))
        ax.set_xlim(-0.5, len(CELLS) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"LPIPS (bar = ± {LEVEL_TOL:g} tolerance)", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, marker="o", linestyle="none"),
               *[plt.Line2D([], [], color=c, marker="D", linestyle=(0, (4, 2))) for c in colors.values()]]
    return style.finish(fig, "RQ3 phase B · the blind test of the stage 18 models at budget 25 (Matrix-Game, predictions frozen before the runs)",
                        handles, ["observed", "predicted by log2 cov + log2 B", "predicted by k + log2 B (loops: added pre-run)",
                                  "interpolated from 17 and 33 (reported)"], out, ncol=2)


# ---- driver -------------------------------------------------------------------------------------------------------------

def make(runs: Path, out: Path, oab_runs: str = "runs/rq3_retention_oab", baseline_runs: str = "runs/rq2_sweep") -> list[Path]:
    runs, oab, base = r._abs(runs), r._abs(oab_runs), r._abs(baseline_runs)
    preds = frozen_predictions()
    want17 = {b: tuple({k for s in DECISION for k in SCATTER[s][b]}) for b in (17, 33)}
    vals = scene_values(runs, oab, base, {**want17, float(BUDGET): tuple(CELLS.values())})
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, name: str) -> None:
        df.to_csv(out / name, index=False, float_format="%.4f")
        written.append(out / name)

    save(power_table(vals, preds), "power.csv")
    v = at25(vals)
    tab = tables(v, preds)
    if len(tab["verdict"]):
        for name in ("levels", "contrast", "verdict"):
            save(tab[name], f"{name}.csv")
        save(v[["set", "workload", "seed", "cell", "y"]].sort_values(["set", "cell", "seed", "workload"]), "scene_values.csv")
        if set(tab["verdict"]["set"]) == set(DECISION):
            written.append(plot(tab, preds, out / "blind25.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_blind25"))
    ap.add_argument("--oab-runs", default="runs/rq3_retention_oab")
    ap.add_argument("--baseline-runs", default="runs/rq2_sweep")
    a = ap.parse_args()
    for f in make(a.root, a.out, oab_runs=a.oab_runs, baseline_runs=a.baseline_runs):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
