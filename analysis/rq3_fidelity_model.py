"""RQ3 phase B stage 18 (no GPU): which kept-set statistic predicts the fidelity level of a retention policy?

    python analysis/rq3_fidelity_model.py runs/rq3_retention --out figures/rq3_fidelity_model
    python scripts/make_figures.py --only rq3_fidelity_model

Every phase B cell (Matrix-Game, budgets 5-33, seed 0; policy kind x budget, as `rq3_retention.py` labels them) on two
decision sets, `oab15` (15 out-and-back scenes, chunks 141-240) and `loops` (20 loops, chunks 45-60); `oab5` (the 5 older
out-and-back scenes) only enters the scene-gain replication. Outcome: LPIPS to the `full` session, scene mean over the window (the level of
`fidelity_summary.csv`). Predictors (`TERMS`): statistics of the kept set, averaged over the same chunks and scenes, from
the traced `ctx_chunks` (`sink_window`: from its definition):
  B, w, k     past chunks kept; recent window length; slots outside sink and window (all nominal)
  old         kept chunks >= 16 back, chunk 0 aside (defined from the kept set, whatever the policy calls its slots)
  cov         mean over past chunks of the distance to the nearest kept one (`dist_to_kept_mean`)
  exact       share of chunks (that have a same-pose chunk >= 16 back) keeping one of them; pose2: one within +-2;
  pdist       mean distance from the nearest of them to the kept set (the workloads' own revisit pairs, as the
              out-and-back slot table; on the loops these are mostly one / two laps back, c-20 / c-40)
  c20, c40    loops only: share of chunks keeping c-20 / c-40 exactly (reported, not in the selection)
Models (`MODELS`): least squares on one term, or one `REACH` term plus log2 B or log2 w. Coefficients are per set
(`separate`), or shared with a per-set intercept (`pooled`, reported).

Protocol, fixed before any fit (docs/results/rq3.md, stage 18): fit on the stage <= 16 cells only. The stage 17 cells
(`TEST`) never enter a fit or the selection. The selected model has the lowest leave-one-budget-out (LOBO) RMSE on the
training cells, averaged over the two decision sets. Success, on the stage 17 cells: S1 level RMSE <= 0.04 on each
set; S2 every contrast W1-W3 / L1-L3 within max(0.03, CI half-width) of the observed mean; S3 over scenes, the per-scene
test RMSE of the selected model is below that of log2 B alone and of cov alone (the better of cov / log cov by LOBO),
CI of the difference excluding 0, on each set. Baseline reported: `lookup` (level of 1+2+30, the trained split at 33).

Scene gain at budget 9 (the spread minus `sink_window` 9; mean of the 4 splits 1+6+2 ... 1+2+6, both seeds of stage 16,
oab15 scenes): which scene-level quantity predicts it? `GAIN_PREDICTORS`, Pearson r, permutation p over scenes (Bonferroni
over the predictors), leave-one-scene-out R^2, and whether the sign repeats in each seed, on the old 5 scenes and on
the loops (seed 0 there; loop splits 1+4+4 and 1+2+6). Rule: G1 p_bonf < 0.05 and the same sign in both seeds; G2 also
the same sign on the old 5 and on the loops.

Files: cells.csv (statistics and levels per cell), models.csv (LOBO / LOCO / train / test RMSE per model and set; `LOCO`:
leave one cell out), contrasts.csv (predicted vs observed stage 17 contrasts per model), scene_test.csv (S3),
prospective.csv (levels the selected model predicts for cells nobody has run, per set; kept sets simulated; frozen, see
`freeze_prospective`: the stage 19 blind test scores against it), scene_gain.csv
(predictor table), scene_gain_values.csv (per scene), model.png, scene_gain.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_fidelity, load_traces
from style import GRID, TEXT, TEXT_2

import rq3_retention as r
from wmh.config import PROJECT_ROOT

MODEL = "matrixgame"
MIN_GAP = r.SAME_POSE_MIN_GAP
BUDGETS = (5, 9, 17, 33)
TEST = [("gap_scene", 33), ("gap_scene_k24", 33), ("gap_scene_k28", 33)]      # stage 17
CONTRASTS = {"W1/L1": (("gap_scene_k28", 33), ("gap_scene_k30", 33)), "W2/L2": (("gap_scene_k24", 33), ("gap_scene_k30", 33)),
             "W3/L3": (("gap_scene_k30", 33), ("gap_scene", 33))}
SETS = {"oab15": {"prefix": "rq3_oab", "runs": "oab_runs", "baseline": False, "late": 141, "ci": "t"},
        "loops": {"prefix": "rq2_loop", "runs": "runs", "baseline": True, "late": 45, "ci": "boot"},
        "oab5": {"prefix": "rq2_oab", "runs": "oab_runs", "baseline": True, "late": 141, "ci": "t"}}
DECISION = ("oab15", "loops")
TERMS = {"B": lambda s: np.log2(s.B), "w": lambda s: np.log2(s.w), "k": lambda s: s.k, "logk": lambda s: np.log2(1 + s.k),
         "old": lambda s: s.old, "cov": lambda s: s["cov"], "logcov": lambda s: np.log2(s["cov"]),
         "exact": lambda s: s.exact, "pose2": lambda s: s.pose2, "logpdist": lambda s: np.log2(1 + s.pdist)}
LOOP_TERMS = {"c20": lambda s: s.c20, "c40": lambda s: s.c40}     # loops only, reported
REACH = ["k", "logk", "old", "cov", "logcov", "exact", "pose2", "logpdist"]
MODELS = {"+".join(t): t for t in [(x,) for x in ("B", "w", *REACH)] + [(x, "B") for x in REACH]
          + [(x, "w") for x in REACH] + [("B", "w")]}
EQ_BAND, LEVEL_TOL = 0.03, 0.04      # S2 (the stage 15-17 equivalence band), S1
GAIN_SPLITS = {"oab15": ["gap_scene_k2", "gap_scene", "gap_scene_k5", "gap_scene_k6"],
               "oab5": ["gap_scene_k2", "gap_scene", "gap_scene_k5", "gap_scene_k6"], "loops": ["gap_scene", "gap_scene_k6"]}
GAIN_PREDICTORS = ["pose2", "logcov", "logpdist", "n_same", "ref_change", "ref_revisit", "seed_spread", "sw17", "gain17"]
# The blind-test predictions as committed at 89bcdfc, before any run at 25 (stage 19 scores against them)
FROZEN = PROJECT_ROOT / "figures/rq3_fidelity_model/prospective.csv"
FROZEN_SHA = "ce17c5c0c3e5738065a1b1ee713f1535323ee04c357a918c365db49bc76fc2c9"
# per set: the prospective cells, (budget, window) of `coverage gap` per scene
PROSPECTIVE = {"oab15": [(13, 2), (13, 4), (25, 2), (25, 4), (25, 8), (33, 1), (33, 12)],
               "loops": [(9, 6), (13, 2), (13, 4), (17, 12), (17, 2), (25, 2), (25, 4), (25, 8), (33, 1), (33, 12)]}


# ---- cells ----------------------------------------------------------------------------------------------------------

def fidelity(runs: Path, baseline: Path | None, prefix: str, seeds=(0,)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same-seed fidelity rows of the set (labelled, common chunks), and the raw rows (for the ceiling)."""
    new = load_fidelity(runs)
    base = load_fidelity(baseline) if baseline is not None else new.iloc[:0]
    new, _ = r.split_repeats(new, base)
    raw = pd.concat([base, new], ignore_index=True) if len(base) else new
    f = raw[(raw.ref_seed == raw.seed) & (raw.ref_policy == raw.model.map(r.REF_POLICY)) & raw.seed.isin(list(seeds))]
    return r.prepare(f, prefix, [MODEL]), raw


def chunk_stats(kept, c: int, same: list[int] | None) -> dict:
    """Statistics of the kept set before chunk c (`same`: earlier same-pose chunks, None = none)."""
    k = np.asarray(sorted(kept))
    out = {"old": int(((c - k >= MIN_GAP) & (k != 0)).sum()),
           "cov": float(np.abs(np.arange(c)[:, None] - k[None]).min(1).mean()),
           "c20": float(c - 20 in kept), "c40": float(c - 40 in kept)}
    if same:
        ex, p2, d = r.revisit_stats(kept, same)
        out.update(exact=float(ex), pose2=float(p2), pdist=d)
    return out


def window_kept(w: int, c: int, sink: int = 1) -> list[int]:
    return sorted(set(range(sink)) | set(range(max(0, c - w), c)))


def set_kept(name: str, t: pd.DataFrame | None, late: int, last: int, f: pd.DataFrame) -> pd.DataFrame:
    """Per (workload, kind, budget, seed) the kept-set statistics averaged over chunks `late`..`last`.

    `t`: traces of the phase B runs (`ctx_chunks`); `sink_window` cells come from the definition."""
    rows = []
    cells = f.drop_duplicates(["workload", "kind", "budget", "seed"])
    same = {w: r.earlier_same_pose(w) for w in cells.workload.unique()}
    by = {} if t is None else {kk: g for kk, g in t.groupby(["workload", "kind", "budget", "seed"])}
    for x in cells.itertuples():
        chunks = range(late, last + 1)
        if x.kind == "sink_window":
            kept = {c: window_kept(int(x.budget) - 1, c) for c in chunks}
        else:
            g = by.get((x.workload, x.kind, x.budget, x.seed))
            if g is None:
                continue
            kept = {int(c): list(k) for c, k in zip(g.chunk_idx, g.ctx_chunks) if late <= c <= last}
        s = pd.DataFrame([chunk_stats(k, c, same[x.workload].get(c)) for c, k in kept.items()]).mean()
        sp = r.split_window(x.kind, x.budget)
        w = int(x.budget) - 1 if x.kind == "sink_window" else int(getattr(x, "policy_window", np.nan))
        rows.append({"set": name, "workload": x.workload, "seed": x.seed, "kind": x.kind, "budget": x.budget,
                     "B": x.budget, "w": w if sp is None else sp, "k": 0 if x.kind == "sink_window" else x.budget - 1 - w,
                     **s.to_dict()})
    return pd.DataFrame(rows)


def cells_table(scene: pd.DataFrame) -> pd.DataFrame:
    """Scene mean of statistics and level per cell."""
    num = ["B", "w", "k", "old", "cov", "exact", "pose2", "pdist", "c20", "c40", "y"]
    c = scene.groupby(["set", "kind", "budget"])[num].mean().reset_index()
    c["scenes"] = scene.groupby(["set", "kind", "budget"]).workload.nunique().values
    c["test"] = [(k, b) in TEST for k, b in zip(c.kind, c.budget)]
    return c


# ---- models ---------------------------------------------------------------------------------------------------------

def design(cells: pd.DataFrame, terms, with_sets: list[str] | None = None) -> np.ndarray:
    """Columns: intercept (or one per set, `with_sets`), then the terms."""
    cols = ([np.ones(len(cells))] if with_sets is None else [(cells["set"] == s).values.astype(float) for s in with_sets])
    return np.column_stack([*cols, *[np.asarray({**TERMS, **LOOP_TERMS}[t](cells), float) for t in terms]])


def fit(cells: pd.DataFrame, terms, with_sets=None) -> np.ndarray:
    return np.linalg.lstsq(design(cells, terms, with_sets), cells.y.values, rcond=None)[0]


def predict(beta: np.ndarray, cells: pd.DataFrame, terms, with_sets=None) -> np.ndarray:
    return design(cells, terms, with_sets) @ beta


def rmse(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def cv_rmse(train: pd.DataFrame, terms, by: str, with_sets=None) -> dict[str, float]:
    """Out-of-fold RMSE per set: fold = one budget (`by` = "budget") or one cell (`by` = "cell")."""
    key = train.budget if by == "budget" else pd.Series(np.arange(len(train)), index=train.index)
    err = pd.Series(np.nan, index=train.index)
    for g in key.unique():
        hold = key == g
        beta = fit(train[~hold], terms, with_sets)
        err[hold] = predict(beta, train[hold], terms, with_sets) - train.y[hold]
    return {s: rmse(err[train["set"] == s]) for s in train["set"].unique()}


def model_table(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per model x set: LOBO / LOCO RMSE on the training cells, in-sample RMSE, and the test-cell RMSE and
    signed errors; `sel_lobo` = the mean LOBO RMSE over the decision sets (the selection criterion)."""
    rows = []
    for mode in ("separate", "pooled"):
        extra = {} if mode == "pooled" else {"mean": (), "c20": ("c20",), "c40": ("c40",)}    # reported, never selected
        for name, terms in {**MODELS, **extra}.items():
            if mode == "separate":
                per = {}
                for s in DECISION:
                    if name in LOOP_TERMS and s != "loops":
                        continue
                    tr = cells[(cells["set"] == s) & ~cells.test]
                    per[s] = (cv_rmse(tr, terms, "budget")[s], cv_rmse(tr, terms, "cell")[s], fit(tr, terms))
            else:
                tr = cells[cells["set"].isin(DECISION) & ~cells.test]
                lo, lc = cv_rmse(tr, terms, "budget", list(DECISION)), cv_rmse(tr, terms, "cell", list(DECISION))
                beta = fit(tr, terms, list(DECISION))
                per = {s: (lo[s], lc[s], beta) for s in DECISION}
            for s, (lobo, loco, beta) in per.items():
                ws = None if mode == "separate" else list(DECISION)
                tr, te = cells[(cells["set"] == s) & ~cells.test], cells[(cells["set"] == s) & cells.test]
                e = predict(beta, te, terms, ws) - te.y.values
                rows.append({"mode": mode, "model": name, "set": s, "n_terms": len(terms), "lobo": lobo, "loco": loco,
                             "train_rmse": rmse(predict(beta, tr, terms, ws) - tr.y.values), "test_rmse": rmse(e),
                             "test_max": float(np.abs(e).max()), **{f"err_{k}": v for k, v in zip(te.kind, e)},
                             "beta": json.dumps([round(float(x), 5) for x in beta])})
    out = pd.DataFrame(rows)
    sel = out[out.model.isin(MODELS)].groupby(["mode", "model"]).lobo.mean().rename("sel_lobo").reset_index()
    return out.merge(sel, on=["mode", "model"], how="left")


def select(models: pd.DataFrame, mode: str = "separate") -> str:
    """The model with the lowest mean LOBO RMSE over the decision sets (training cells only)."""
    m = models[(models["mode"] == mode) & models.model.isin(MODELS)].drop_duplicates("model")
    return m.sort_values("sel_lobo").model.iloc[0]


def set_best(models: pd.DataFrame, s: str) -> str:
    """The model with the lowest LOBO RMSE on set `s` alone (training cells only). Added after the fit: the selected model's
    errors differ by set, so the prospective table and S3 also carry the per-set choice."""
    m = models[(models["mode"] == "separate") & (models["set"] == s) & models.model.isin(MODELS)]
    return m.sort_values("lobo").model.iloc[0]


def contrasts(cells: pd.DataFrame, obs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The stage 17 contrasts per model and decision set: predicted (fit on the training cells) vs observed (mean, CI),
    and whether |error| <= max(EQ_BAND, half the CI width). Baselines: `lookup` predicts 1+2+30 for every 33 split."""
    rows = []
    for s in DECISION:
        tr = cells[(cells["set"] == s) & ~cells.test]
        c = cells[cells["set"] == s].set_index(["kind", "budget"])
        for name, terms in {**MODELS, "lookup": None}.items():
            for row, (a, b) in CONTRASTS.items():
                if terms is None:
                    pred = 0.0
                else:
                    beta = fit(tr, terms)
                    pa, pb = (predict(beta, c.loc[[x]].reset_index(), terms)[0] for x in (a, b))
                    pred = pa - pb
                o = obs[s].loc[row]
                rows.append({"set": s, "row": row, "model": name, "pred": pred, "obs": o["mean"], "ci_lo": o.lo, "ci_hi": o.hi,
                             "err": pred - o["mean"], "tol": max(EQ_BAND, (o.hi - o.lo) / 2)})
    out = pd.DataFrame(rows)
    out["ok"] = out.err.abs() <= out.tol
    return out


def observed_contrasts(scene: pd.DataFrame, s: str) -> pd.DataFrame:
    """Scene-paired observed contrasts of the stage 17 rows on set `s`."""
    piv = scene[scene["set"] == s].pivot_table(index="workload", columns=["kind", "budget"], values="y")
    out = {}
    for row, (a, b) in CONTRASTS.items():
        x = (piv[a] - piv[b]).values
        lo, hi = r.interval(x, SETS[s]["ci"])
        out[row] = {"mean": x.mean(), "lo": lo, "hi": hi}
    return pd.DataFrame(out).T


def scene_errors(scene: pd.DataFrame, terms, s: str) -> pd.Series:
    """Per scene: fit `terms` to that scene's training cells, RMSE over its test cells (its own kept-set statistics)."""
    out = {}
    for wl, g in scene[scene["set"] == s].groupby("workload"):
        te = np.array([(k, b) in TEST for k, b in zip(g.kind, g.budget)])
        beta = fit(g[~te], terms)
        out[wl] = rmse(predict(beta, g[te], terms) - g.y.values[te])
    return pd.Series(out)


def scene_test(scene: pd.DataFrame, models: pd.DataFrame, chosen: dict[str, str]) -> pd.DataFrame:
    """S3: per-scene test RMSE of the model `chosen` per set minus the baselines' (log2 B; cov or logcov, the lower LOBO)."""
    sep = models[(models["mode"] == "separate") & models.model.isin(["cov", "logcov"])].drop_duplicates("model")
    covm = sep.sort_values("sel_lobo").model.iloc[0]
    rows = []
    for s in DECISION:
        mine = scene_errors(scene, MODELS[chosen[s]], s)
        for base in dict.fromkeys(["B", covm]):
            other = scene_errors(scene, MODELS[base], s)
            d = (mine - other).values
            lo, hi = r.interval(d, SETS[s]["ci"])
            rows.append({"set": s, "model": chosen[s], "baseline": base, "rmse_model": mine.mean(), "rmse_baseline": other.mean(),
                         "diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "model_better": int((d < 0).sum()), "scenes": len(d)})
    return pd.DataFrame(rows)


# ---- prospective predictions ------------------------------------------------------------------------------------------

def simulated_cells(scenes: dict[str, list[str]], last: dict[str, int]) -> pd.DataFrame:
    """Kept-set statistics of the `PROSPECTIVE` cells (per set, simulated from the policy as `simulate_kept.py` does)."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "rq3"))
    from simulate_kept import simulate

    rows = []
    for s, wls in scenes.items():
        for b, w in PROSPECTIVE[s]:
            cfg = {"name": "coverage", "sink": 1, "window": w, "k": b - 1 - w, "spread": "gap", "per_scene": True}
            for wl in wls:
                kept = simulate(cfg, wl, 0, last[s] + 1)
                same = r.earlier_same_pose(wl)
                st = pd.DataFrame([chunk_stats(kept[c], c, same.get(c)) for c in range(SETS[s]["late"], last[s] + 1)]).mean()
                rows.append({"set": s, "kind": f"gap {b} = 1+{w}+{b - 1 - w}", "budget": b, "B": b, "w": w, "k": b - 1 - w, **st})
    return pd.DataFrame(rows).groupby(["set", "kind", "budget"]).mean().reset_index()


def prospective(sim: pd.DataFrame, cells: pd.DataFrame, chosen: str, best: dict[str, str]) -> pd.DataFrame:
    """Levels of unrun cells: the chosen model refit on every cell (stage 17 included; `fit16`: stages <= 16 only); `pred_setbest`: the per-set model (`set_best`), refit on every cell."""
    out = sim[["set", "kind", "budget", "w", "k", "cov", "pose2"]].copy()
    for col, sub in (("pred", cells), ("pred_fit16", cells[~cells.test])):
        out[col] = np.concatenate([predict(fit(sub[sub["set"] == s], MODELS[chosen]), sim[sim["set"] == s], MODELS[chosen])
                                   for s in dict.fromkeys(sim["set"])])
    out["setbest"] = out["set"].map(best)
    out["pred_setbest"] = np.concatenate([predict(fit(cells[cells["set"] == s], MODELS[best[s]]), sim[sim["set"] == s],
                                                  MODELS[best[s]]) for s in dict.fromkeys(sim["set"])])
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_prospective(pro: pd.DataFrame, path: Path) -> Path:
    """Write `prospective.csv` only where there is none. An existing file is never touched, whatever the rebuild computes (a
    warning says if it now differs); in the committed place a table other than `FROZEN_SHA` is refused, not recreated."""
    text = pro.to_csv(index=False, float_format="%.4f", lineterminator="\n")
    if path.exists():
        if path.read_text() != text:
            print(f"warning: {path} is frozen (stage 18 predictions) and differs from the recomputed table; kept as committed")
    elif path.resolve() == FROZEN.resolve() and hashlib.sha256(text.encode()).hexdigest() != FROZEN_SHA:
        raise RuntimeError(f"{path} is missing and the recomputed table is not the committed one; "
                           f"restore it: git checkout 89bcdfc -- {FROZEN.relative_to(PROJECT_ROOT)}")
    else:
        path.write_text(text)
    return path


# ---- scene gain at 9 ------------------------------------------------------------------------------------------------

def gains(scene: pd.DataFrame, s: str) -> pd.DataFrame:
    """Per scene and seed: mean over the splits of level(split) - level(sink_window 9), seed columns and their mean."""
    g = scene[(scene["set"] == s) & (scene.budget == 9)]
    piv = g.pivot_table(index=["workload", "seed"], columns="kind", values="y")
    gain = piv[GAIN_SPLITS[s]].mean(axis=1) - piv["sink_window"]
    out = gain.unstack("seed").add_prefix("seed").reset_index()
    out["mean"] = out.filter(like="seed").mean(axis=1)
    return out


def gain_predictors(scene: pd.DataFrame, s: str, ceil: pd.Series, ref_runs: Path) -> pd.DataFrame:
    """Per scene: the `GAIN_PREDICTORS` columns, from quantities that are not the budget-9 arms' outcome."""
    d = scene[(scene["set"] == s)]
    d9 = d[d.kind.isin(GAIN_SPLITS[s]) & (d.budget == 9)]
    out = d9.groupby("workload")[["pose2", "cov", "pdist"]].mean()
    out["logcov"], out["logpdist"] = np.log2(out["cov"]), np.log2(1 + out["pdist"])
    d0 = d[d.seed == 0].pivot_table(index="workload", columns=["kind", "budget"], values="y")
    out["sw17"] = d0[("sink_window", 17)]
    out["gain17"] = d0[("gap_scene_k12", 17)] - d0[("sink_window", 17)]
    out["seed_spread"] = ceil
    rows = {}
    for wl in out.index:
        same, n = r.earlier_same_pose(wl), []
        late, last = SETS[s]["late"], (60 if s == "loops" else 240)
        for c in range(late, last + 1):
            n.append(np.log2(1 + len(same.get(c, []))))
        fr = reference_change(ref_runs / MODEL / wl / "full" / "clean-seed0" / "keyframes", same, late, last)
        rows[wl] = {"n_same": float(np.mean(n)), **fr}
    return out.join(pd.DataFrame(rows).T)[GAIN_PREDICTORS]


def reference_change(kf: Path, same: dict[int, list[int]], late: int, last: int) -> dict:
    """Mean |pixel difference| (0-255) of the reference session between consecutive chunk-end frames, and between a chunk
    and its earlier same-pose chunks (mean over them): chunks `late`..`last` that have the frames."""
    from PIL import Image

    cache: dict[int, np.ndarray] = {}

    def frame(c: int):
        p = kf / f"chunk{c:04d}.png"
        if c not in cache:
            cache[c] = np.asarray(Image.open(p).convert("RGB").resize((320, 176))).astype(np.int16) if p.exists() else None
        return cache[c]

    step, rev = [], []
    for c in range(late, last + 1):
        a = frame(c)
        if a is None:
            continue
        b = frame(c - 1)
        if b is not None:
            step.append(np.abs(a - b).mean())
        ds = [np.abs(a - frame(e)).mean() for e in same.get(c, []) if frame(e) is not None]
        if ds:
            rev.append(np.mean(ds))
    return {"ref_change": float(np.mean(step)), "ref_revisit": float(np.mean(rev)) if rev else np.nan}


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else np.nan


def spearman(x, y) -> float:
    return pearson(pd.Series(np.asarray(x, float)).rank(), pd.Series(np.asarray(y, float)).rank())


def perm_p(x, y, n: int = 20000, seed: int = 0) -> float:
    """Two-sided permutation p of |Pearson r| over scenes."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = abs(pearson(x, y))
    if np.isnan(obs):
        return np.nan
    rng = np.random.default_rng(seed)
    xc, y0 = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    hits = 0
    for _ in range(n):
        hits += abs(np.mean(xc * rng.permutation(y0))) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def loso_r2(x, y) -> float:
    """1 - PRESS / TSS of the univariate line, leaving one scene out."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    press = 0.0
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        b = np.polyfit(x[m], y[m], 1)
        press += (y[i] - np.polyval(b, x[i])) ** 2
    return float(1 - press / ((y - y.mean()) ** 2).sum())


def scene_gain_table(gain15: pd.DataFrame, p15: pd.DataFrame, gain5, p5, gainl, pl) -> pd.DataFrame:
    """Per predictor: r, permutation p, Bonferroni p, LOSO R^2 on the 15 scenes' two-seed mean gain; r in each seed; r
    on the old 5 (seed 0) and on the loops. Verdict per the rule."""
    m = gain15.set_index("workload").join(p15)
    m5, ml = gain5.set_index("workload").join(p5), gainl.set_index("workload").join(pl)
    seeds = [c for c in m.columns if c.startswith("seed") and c[4:].isdigit()]
    rows = []
    for p in GAIN_PREDICTORS:
        x = m[p]
        row = {"predictor": p, "scenes": len(m), "r": pearson(x, m["mean"]), "rho": spearman(x, m["mean"]),
               "p_perm": perm_p(x, m["mean"]), "loso_r2": loso_r2(x, m["mean"]),
               **{f"r_{s}": pearson(x, m[s]) for s in seeds}, "r_old5": pearson(m5[p], m5["mean"]),
               "r_loops": pearson(ml[p], ml["mean"]), "p_loops": perm_p(ml[p], ml["mean"])}
        row["p_bonf"] = min(1.0, row["p_perm"] * len(GAIN_PREDICTORS))
        sgn = np.sign(row["r"])
        row["g1"] = bool(row["p_bonf"] < 0.05 and all(np.sign(row[f"r_{s}"]) == sgn for s in seeds))
        row["g2"] = bool(row["g1"] and np.sign(row["r_old5"]) == sgn and np.sign(row["r_loops"]) == sgn)
        rows.append(row)
    return pd.DataFrame(rows)


# ---- figures ------------------------------------------------------------------------------------------------------------

SHORT_SET = {"oab15": "Out-and-back, 15 scenes", "loops": "Loops, 20 scenes"}


def plot_models(cells: pd.DataFrame, models: pd.DataFrame, chosen: str, out: Path) -> Path:
    """Row 1: LOBO RMSE (hollow) and stage 17 RMSE (filled) per model. Row 2: the chosen model, predicted vs observed."""
    fig, axes = style.subplots(2, 2, figsize=(13, 11.5), squeeze=False)
    blue, orange = style.SERIES[0], style.SERIES[1]
    for j, s in enumerate(DECISION):
        m = models[(models["mode"] == "separate") & (models["set"] == s)].sort_values("lobo", ascending=False)
        ax = axes[0, j]
        style.panel_title(ax, f"{SHORT_SET[s]} · RMSE per model (best at the top)")
        y = np.arange(len(m))
        ax.hlines(y, m.lobo, m.test_rmse, color=GRID, linewidth=1.2, zorder=1)
        ax.plot(m.lobo, y, "o", mfc="none", color=TEXT_2, markersize=5, linestyle="none")
        ax.plot(m.test_rmse, y, "o", color=orange, markersize=5, linestyle="none")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{n}{' ★' if n == chosen else ''}" for n in m.model], fontsize=7)
        ax.axvline(LEVEL_TOL, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlabel("RMSE of the LPIPS level", fontsize=9, color=TEXT_2)
        ax = axes[1, j]
        c = cells[cells["set"] == s]
        tr, te = c[~c.test], c[c.test]
        beta = fit(tr, MODELS[chosen])
        for sub, kw in ((tr, dict(mfc="none", color=blue)), (te, dict(color=orange))):
            ax.plot(predict(beta, sub, MODELS[chosen]), sub.y, "o", markersize=6, linestyle="none", **kw)
        lim = [0, float(max(c.y.max(), 0.1)) * 1.1]
        ax.plot(lim, lim, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        style.panel_title(ax, f"{SHORT_SET[s]} · selected model ({chosen}), fit on stages ≤ 16")
        ax.set_xlabel("Predicted LPIPS", fontsize=9, color=TEXT_2)
        ax.set_ylabel("Observed LPIPS", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], marker="o", mfc="none", color=TEXT_2, linestyle="none"),
               plt.Line2D([], [], marker="o", color=orange, linestyle="none"),
               plt.Line2D([], [], marker="o", mfc="none", color=blue, linestyle="none"),
               plt.Line2D([], [], color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))]
    return style.finish(fig, "RQ3 phase B · which kept-set statistic predicts the fidelity level (Matrix-Game, seed 0)", handles,
                        ["RMSE, one budget left out (stages ≤ 16)", "stage 17 cells (held out): RMSE / observed",
                         "stage ≤ 16 cells", "tolerance / equality"], out, ncol=2)


def plot_gain(tab: pd.DataFrame, gain15: pd.DataFrame, p15: pd.DataFrame, out: Path) -> Path:
    """Left: r per predictor (two-seed, each seed, old 5, loops). Right: the gain against the predictor with the largest |r|."""
    fig, axes = style.subplots(1, 2, figsize=(13, 4.8), squeeze=False)
    cols = {"r": ("two-seed mean", style.SERIES[0], "o"), "r_seed0": ("seed 0", TEXT_2, "<"), "r_seed1": ("seed 1", TEXT_2, ">"),
            "r_loops": ("loops (seed 0)", style.SERIES[2], "s")}
    t = tab.iloc[np.argsort(tab.r.abs().values)]
    y = np.arange(len(t))
    ax = axes[0, 0]
    style.panel_title(ax, "Per-scene gain of a spread at 9, correlation with predictors")
    for c, (lab, col, mk) in cols.items():
        if c in t:
            ax.plot(t[c], y, mk, color=col, markersize=6, linestyle="none", label=lab)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{p}{' ✓' if g else ''}" for p, g in zip(t.predictor, t.g1)], fontsize=9)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Pearson r over scenes (✓ = p_bonf < 0.05, same sign in both seeds)", fontsize=9, color=TEXT_2)
    ax = axes[0, 1]
    best = tab.iloc[int(tab.r.abs().values.argmax())].predictor
    m = gain15.set_index("workload").join(p15)
    ax.plot(m[best], m["mean"], "o", color=style.SERIES[0], markersize=7, linestyle="none")
    for wl, rr in m.iterrows():
        ax.annotate(wl.replace("rq3_oab_", "n"), (rr[best], rr["mean"]), xytext=(4, 3), textcoords="offset points", fontsize=7,
                    color=TEXT_2)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    style.panel_title(ax, f"Gain against {best} (|r| largest)")
    ax.set_xlabel(best, fontsize=9, color=TEXT_2)
    ax.set_ylabel("LPIPS, spread at 9 - sink_window 9", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=c, marker=mk, linestyle="none") for _, c, mk in cols.values()]
    return style.finish(fig, "RQ3 phase B · what predicts the per-scene gain of a spread at budget 9 (Matrix-Game, 15 scenes)",
                        handles, [v[0] for v in cols.values()], out)


# ---- driver -------------------------------------------------------------------------------------------------------------

def ceiling_by_scene(raw: pd.DataFrame, prefix: str, late: int) -> pd.Series:
    c = r.ceiling_rows(raw, prefix, [MODEL])
    return c[c.chunk >= late].groupby("workload").lpips.mean()


def build_scene_table(runs: Path, oab_runs: Path, baseline: Path) -> tuple[pd.DataFrame, dict]:
    """The long table (set, workload, seed, kind, budget, statistics, y), plus per-set extras (ceilings, scene lists)."""
    t = {"oab": load_traces(oab_runs), "loops": load_traces(runs)}
    out, extra = [], {}
    for s, cfg in SETS.items():
        src = runs if cfg["runs"] == "runs" else oab_runs
        tr = t["loops"] if cfg["runs"] == "runs" else t["oab"]
        seeds = (0, 1) if s == "oab15" else (0,)
        f, raw = fidelity(src, baseline if cfg["baseline"] else None, cfg["prefix"], seeds)
        f = f[f.budget.isin(BUDGETS)]
        last = int(f.chunk.max())
        # per scene and seed, over the common chunks of the decision window
        keep = [g for _, g in f.groupby("seed") if len(g)]
        parts = []
        for g in keep:
            g = r.common_chunks(r.complete_policies(g, [int(g.seed.iloc[0])]))
            parts.append(g)
        f = pd.concat(parts, ignore_index=True)
        late = f[(f.chunk >= cfg["late"]) & (f.kind != "native")]
        y = late.groupby(["workload", "kind", "budget", "seed"]).lpips.mean().rename("y").reset_index()
        tt = r._trace_kinds(tr, cfg["prefix"], [MODEL])
        k = set_kept(s, tt, cfg["late"], last, late)
        out.append(k.merge(y, on=["workload", "kind", "budget", "seed"], how="inner"))
        extra[s] = {"ceil": ceiling_by_scene(raw, cfg["prefix"], cfg["late"]), "scenes": sorted(f.workload.unique()), "last": last}
    return pd.concat(out, ignore_index=True), extra


def make(runs: Path, out: Path, oab_runs: str = "runs/rq3_retention_oab", baseline_runs: str = "runs/rq2_sweep") -> list[Path]:
    runs, oab, base = r._abs(runs), r._abs(oab_runs), r._abs(baseline_runs)
    scene, extra = build_scene_table(runs, oab, base)
    out.mkdir(parents=True, exist_ok=True)
    s0 = scene[scene.seed == 0]
    cells = cells_table(s0)
    models = model_table(cells)
    chosen = select(models)
    obs = {s: observed_contrasts(s0, s) for s in DECISION}
    con = contrasts(cells, obs)
    best = {s: set_best(models, s) for s in DECISION}
    dec = s0[s0["set"].isin(DECISION)]
    st = pd.concat([scene_test(dec, models, {s: chosen for s in DECISION}).assign(which="selected"),
                    scene_test(dec, models, best).assign(which="set_best")], ignore_index=True)
    sim = simulated_cells({s: extra[s]["scenes"] for s in DECISION}, {s: extra[s]["last"] for s in DECISION})
    pro = prospective(sim, cells, chosen, best)
    g = {s: gains(scene, s) for s in SETS}
    p = {s: gain_predictors(scene, s, extra[s]["ceil"], (base if SETS[s]["baseline"] else oab)) for s in SETS}
    tab = scene_gain_table(g["oab15"], p["oab15"], g["oab5"], p["oab5"], g["loops"], p["loops"])
    vals = pd.concat([g[s].assign(set=s).set_index("workload").join(p[s]).reset_index() for s in SETS], ignore_index=True)
    written = []
    for df, name in ((cells, "cells.csv"), (models.sort_values(["mode", "set", "lobo"]), "models.csv"), (con, "contrasts.csv"),
                     (st, "scene_test.csv"), (tab, "scene_gain.csv"), (vals, "scene_gain_values.csv")):
        df.to_csv(out / name, index=False, float_format="%.4f")
        written.append(out / name)
    written.append(freeze_prospective(pro, out / "prospective.csv"))
    written.append(plot_models(cells, models, chosen, out / "model.png"))
    written.append(plot_gain(tab, g["oab15"], p["oab15"], out / "scene_gain.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_fidelity_model"))
    ap.add_argument("--oab-runs", default="runs/rq3_retention_oab")
    ap.add_argument("--baseline-runs", default="runs/rq2_sweep")
    a = ap.parse_args()
    for f in make(a.root, a.out, oab_runs=a.oab_runs, baseline_runs=a.baseline_runs):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
