"""RQ3 phase B: fidelity to the full-history session vs retained budget, per policy.

    python analysis/rq3_retention.py runs/rq2_sweep --out figures/rq3_retention
    python scripts/make_figures.py --only rq3_retention

Reads the `fidelity` scorer (`wmh/eval/fidelity.py`, `analysis/load.py: load_fidelity`): per chunk, LPIPS
between a run's chunk-end frame and the same session (model, workload, seed) under the reference policy
(LingBot `sink_window` 1 + 32, Matrix-Game `full`). `runs` plus `baseline_runs` (the `rq2_sweep` budgets)
are pooled, so phase B policies sit on the `sink_window` curve. One workload set at a time (`workloads`, below; every
chunk of a loop or out-and-back scene has a keyframe).

Budget = past chunks kept: `sink_window` 1 + w, `view_overlap` / `coverage` 1 + w + k, Matrix-Game `native` 1 (its
previous chunk), `full` / LingBot `native` all of them (LingBot's OOM at chunk 38, so only chunks 34-37
differ from the 1 + 32 reference).

Summary per (model, policy), in two chunk windows (`chunks` column): `common_from`..60 (the same chunks for
every budget; 18 = after the largest phase B budget, 17, starts evicting) and `late_from`..60 (after every
budget has diverged, so a larger budget's later onset doesn't count; the phase B decision window). Per scene
the mean LPIPS over the window, then mean and bootstrap 95% CI over scenes. Floor: the phase A capture replays
(`floor_runs`, same latents) against their clean twins: 0 for LingBot (bit-exact), Matrix-Game's VAE decode
noise between processes. "Ceiling" (the plan's name): the reference policy with a different seed (`full` seed 1,
in `runs`) scored against the seed-0 reference. It turned out *not* to be an upper bound: with full history the two
seeds stay close (Matrix-Game ~0.30 late, below every budget <= 17), so it measures the seed-to-seed spread of the
full-history session, and `norm_mean` = (mean - floor) / (ceiling - floor) is the distance in units of that spread
(> 1 = further from the reference than a re-roll of the noise with full history).

Runs in `runs` that repeat a `baseline_runs` session (same model, workload, policy, seed: the stage 1
regression runs) are left out of the analysis, the baseline's copy is used; scored against that copy
(`evaluate.py --ref-policy <model>=<their tag>`) they go into `fidelity_regression.csv` instead.

  fidelity.png            LPIPS to the reference per chunk (one line per budget); late-window mean vs budget
                          with phase B policies on the `sink_window` curve; and (phase B) the per-chunk paired
                          difference to `sink_window` at the same budget
  fidelity_summary.csv    per window x model x policy: budget, mean / CI / scene IQR, onset (first chunk >
                          `onset_lpips`), and for phase B policies the equivalent `sink_window` budget (where
                          their mean falls on the `sink_window` curve, log-interpolated)
  fidelity_pairs.csv      per window: paired differences between neighbouring `sink_window` budgets, each
                          phase B policy vs `sink_window` at the same budget, every pair of phase B policies with
                          the same budget and re-admission setting, re-admission vs irreversible, and `gap`
                          / `gap_scene` (irreversible) vs every re-admission kind at its budget (stages 7-8) and
                          vs `sink_window` one doubling up (stage 9; also the stage 10 splits `gap_scene_k<k>`)
  fidelity_floor.csv      per model: LPIPS / PSNR of the capture replays vs their clean twins
  fidelity_ceiling.csv    per window x model: LPIPS of the seed-1 reference to the seed-0 one (mean, CI over scenes);
                          the seed spread of the full-history session, not a maximum (see above)
  fidelity_regression.csv per repeated session: LPIPS / PSNR to its baseline copy (max over chunks)
  retention_slots.csv     what the k extra slots hold in the late window (age, one lap back, how far a past
                          chunk is from the nearest kept one), per policy
  retention_cost.csv      KV / peak memory, chunk time, and for re-admission runs (stage 2) `kv_swap` time
                          (split into ms per chunk offloaded / restored) and host memory

Phase B kinds: `view_overlap` (rank overlap), `random` (view_overlap rank random), `even` / `stratified`
(`coverage` spread even / stratified, stage 3), `random2` (rank random with `policy_seed: 1`, a second draw for
the same sessions, stage 4; `random` is draw 1, i.e. policy seed = session seed 0). The random rules draw from
the same candidates in every scene with the same seed, so each draw is one chunk schedule shared by all 20
scenes: `random` - `random2` measures how much two schedules of the same rule differ, on the same footing as
two rules. With both draws, every other kind is also paired with their per-scene mean (`random 1-2 mean`).
`random_scene` (rank random with `per_scene: true`, stage 5): the draw is seeded per scene, so each scene has its own
schedule and the scene bootstrap covers draw-to-draw variance; the valid comparison for a random rule. `gap`
(`coverage` spread gap, stage 6): irreversible, evicts the candidate whose removal leaves the smallest gap, so old
chunks stay alive spread over history without poses or re-admission; `gap_scene` (`per_scene: true`, stage 8):
the same rule with equal-gap ties broken by a per-scene RNG, so each scene has its own schedule. A `coverage` run
whose window and k differ (another split of the same budget, stage 10) is its own kind with k appended:
`gap_scene_k3` at budget 5 is 1+1+3, `gap_scene_k1` 1+3+1 (`gap_scene` 5 stays 1+2+2); at 17 (stage 12, out-and-back
scenes) `gap_scene_k4` is 1+12+4, `gap_scene_k12` 1+4+12 (`gap_scene` 17 stays 1+8+8); stage 13 adds `gap_scene_k14`
1+2+14 and `gap_scene_k15` 1+1+15 (and runs 1+4+12, 1+1+15 on the loops too); stage 14 runs the 2-chunk-window rule
at the other budgets, `gap_scene_k6` 1+2+6 (`gap_scene` 9 stays 1+4+4) and `gap_scene_k30` 1+2+30 (the only phase B
kind at 33; there the common window's chunks 18-33 precede its first eviction), on both sets; stage 15 the window side
of the split at 9 on the out-and-back scenes, `gap_scene_k2` 1+6+2 and `gap_scene_k5` 1+3+5; stage 17 the window
side of the split at 33 on both sets, `gap_scene_k28` 1+4+28, `gap_scene_k24` 1+8+24 and `gap_scene` 33 = 1+16+16; stage 19
the blind test at 25, `gap_scene_k22` 1+2+22 and `gap_scene_k16` 1+8+16 (`rq3_blind25.py`). The fourth
figure row is re-admission kinds minus `random readmit`, or minus `random_scene readmit` where that is the random arm.
Re-admission runs (policy `readmit: true`, stage 2) are their own
kinds, e.g. "random readmit", paired with `sink_window`, each other, and their irreversible counterpart at the
same budget.
`sink_window` with `readmit` selects exactly what it does without, so those runs are regression repeats of
the baseline session (through the offload path).

Workload sets (stage 11): `workloads` is the name prefix of the set analysed (default the 20 rq2 loops, `rq2_loop`;
`rq2_oab` = the 5 out-and-back scenes, 241 chunks, `configs/figures.yaml: rq3_retention_oab`). The windows run from
`common_from` / `late_from` to the set's last chunk, and the chunk-window labels say so ("45-60", "141-240"). `lap`:
chunks per lap for the slot table's one-lap-back columns (loops); `lap: null` replaces them by columns from the
workloads' own revisit pairs (earlier chunks with the same commanded end pose, `wmh/workloads/builders.py`), for
paths without laps (same-pose chunks >= 16 chunks back, so short back-and-forth swings that the window holds anyway
don't count). `ci`: `boot` (percentile bootstrap over scenes, default) or `t` (Student t over scenes, for small
scene counts, where the bootstrap interval is too narrow: with 5 scenes it excludes 0 whenever 5/5 agree in sign).
With the defaults, every loop CSV is byte-identical to before.

More scenes (stage 15): `workloads` may be a list of prefixes, e.g. `[rq2_oab, rq3_oab]` = the 5 rq2 out-and-back
scenes plus 15 new ones (`configs/workloads/rq3_oab.yaml`) whose `full` / `sink_window` / `native` sessions are in
`runs` (the experiment restricts those policies to the new scenes), not in `baseline_runs`. `models` limits the
models (Matrix-Game only there: LingBot has only the 5 rq2 scenes). Only policies run on every scene a model has in the
set are analysed (`complete_policies`), so each model's rows are over one scene set; on every earlier set this drops
nothing.

Seeds (stage 16): `seeds` are the session seeds analysed (default `[0]`, every earlier figure). Each run is scored
against the reference session with its own seed, so a seed-1 run is compared with `full` seed 1. With several seeds,
`complete_policies` keeps the policies run in every (scene, seed) session, a scene's value is the mean over its seeds
of the per-seed means, and the CI is still over scenes (seeds within a scene are not independent samples of the scene
effect). The slot and cost tables cover the same sessions (plus the reference policy's runs and the regression
repeats, as before). Two more tables:
  fidelity_seeds.csv      (two or more seeds) per policy and per paired difference of `fidelity_pairs.csv`: the mean per
                          seed, the seed mean with its CI, and the split of the per-scene scatter of one seed into seed
                          noise (`noise_sd`: within a scene, across seeds) and scene effect (`scene_sd`: across scenes of
                          the seed mean, less its noise part), `noise_share` = noise var / (noise + scene var), and
                          `seed_r`, the correlation over scenes of seeds 0 and 1
  fidelity_window.csv     per budget with >= 3 points on the split curve (`sink_window` = 1 + w, and the irreversible
                          per-scene `gap` splits 1 + w + k): per scene the least-squares slope of LPIPS on the window length
                          w, mean and CI over scenes, scenes with a negative slope (stage 15's post hoc trend at 9). A
                          linear summary: at 17 the curve is not monotone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_fidelity, load_traces
from matplotlib.colors import to_rgb
from rq2_pareto import MODEL_COLORS
from rq3_attention import SHORT
from style import LINE, SURFACE, TEXT, TEXT_2

from wmh.config import PROJECT_ROOT, workload_path
from wmh.eval.fidelity import REF_POLICY
from wmh.workloads.schema import Workload

MODELS = ["lingbot", "matrixgame"]
_KINDS = ["view_overlap", "even", "stratified", "gap", "gap_scene_k1", "gap_scene_k3", "gap_scene_k4", "gap_scene_k6",
          "gap_scene_k22", "gap_scene_k16", "gap_scene_k24", "gap_scene_k28", "gap_scene_k30", "gap_scene_k15", "gap_scene_k14", "gap_scene_k12",
          "gap_scene_k5", "gap_scene_k2", "gap_scene", "random", "random2", "random_scene"]   # pair order: a - b for a
                                                                                             # listed before b
PHASE_B = _KINDS + [f"{k} readmit" for k in _KINDS]
GAP = [k for k in _KINDS if k.startswith("gap")]    # the irreversible spread rule, every split
# row 2 marker and x nudge (log axis), row 3-4 dash per kind (re-admission: hollow marker, ink line)
KIND_STYLE = {"view_overlap": ("D", 1.06, "-"), "random": ("s", 1 / 1.06, (0, (3, 2))),
              "even": ("^", 1.19, (0, (1, 1.5))), "stratified": ("v", 1 / 1.19, (0, (5, 1.5, 1, 1.5))),
              "random2": ("X", 1 / 1.32, (0, (7, 2))), "random_scene": ("P", 1.32, (0, (2, 1, 2, 3))),
              "gap": ("h", 1 / 1.19, (0, (6, 1.5, 1, 1.5, 1, 1.5))), "gap_scene": ("*", 1 / 1.5, (0, (4, 1, 1, 1))),
              "gap_scene_k1": ("<", 1.19, (0, (1, 3))), "gap_scene_k3": (">", 1.5, (0, (8, 2, 2, 2))),
              # stage 12 (budget 17): "<" = window-heavy split, as at 5; 1+4+12 has its own style since stage 13 runs it
              # on the loops, next to 1+1+3
              "gap_scene_k4": ("<", 1.19, (0, (1, 3))), "gap_scene_k12": ("8", 1.5, (0, (6, 2, 2, 2, 2, 2))),
              # stage 13 (budget 17): the minimal-window end, nudges free at 17 on both workload sets
              "gap_scene_k14": ("p", 1.32, (0, (3, 1, 1, 1, 1, 1))), "gap_scene_k15": ("d", 1 / 1.32, (0, (2, 2))),
              # stage 14: the 2-chunk-window rule at 9 and 33, nudges free at those budgets on both workload sets
              "gap_scene_k6": ("x", 1.5, (0, (5, 1, 1, 1, 1, 1, 1, 1))), "gap_scene_k30": ("+", 1.32, (0, (5, 1))),
              # stage 15 (budget 9, out-and-back scenes): the window side of the split, thin "tri" markers of their own
              "gap_scene_k2": ("1", 1.19, (0, (2, 1, 2, 1, 6, 1))), "gap_scene_k5": ("2", 1 / 1.19, (0, (1, 1, 1, 4))),
              # stage 17 (budget 33, both sets): the window side of the split, tri markers as at 9; at 33 the nudges are
              # 1+8+24 1/1.19, 1+16+16 (`gap_scene`, see NUDGE_AT) 1/1.09, sink_window 1, 1+4+28 1.19, 1+2+30 1.32
              "gap_scene_k24": ("3", 1 / 1.19, (0, (8, 1, 1, 1))), "gap_scene_k28": ("4", 1.19, (0, (2, 1, 1, 1))),
              # stage 19 (budget 25, both sets): 25 has no sink_window, so its two points sit between the 17 and 33 clusters
              "gap_scene_k22": ("H", 1.0, (0, (3, 1, 1, 1, 1, 1, 1, 1))), "gap_scene_k16": ((4, 1, 0), 1.06, (0, (4, 1, 4, 1, 1, 1)))}
# x nudge of a kind at one budget, where its own would land among another budget's points: `gap_scene` 33 at 33 / 1.5 = 22
# sat inside the budget-17 cluster (17 / 1.5 .. 17 * 1.5) and read as a 17 point (stage 17)
NUDGE_AT = {("gap_scene", 33): 1 / 1.09,
            ("gap_scene_k12", 17): 1.25}    # 17 * 1.5 = 25.5, on the stage 19 points at 25
NUDGE_READMIT = 1.07    # extra x nudge for re-admission markers
LAP = 20   # chunks per lap on the rq2 loops (a still chunk + 3 laps = 61)
N_CHUNKS = 61
BOOT = 2000
SETS = {"rq2_loop": "loops", "rq2_oab": "out-and-back scenes", "rq3_oab": "out-and-back scenes"}   # prefix -> title
SAME_POSE_MIN_GAP = 16    # slot table without laps: long-gap revisits only (RQ2's long gaps; short ones sit in the window)
# Student t 0.975 quantiles by degrees of freedom (no scipy in the analysis env); normal beyond 30
T975 = dict(enumerate([np.nan, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
                       2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060,
                       2.056, 2.052, 2.048, 2.045, 2.042])) | {39: 2.023}    # 39: stage 20's 40 sessions


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def budget(row) -> float:
    """Past chunks kept (NaN = unbounded)."""
    name = row.policy_name
    if name == "sink_window":
        return 1 + row.policy_window
    if name in ("view_overlap", "coverage"):
        return 1 + row.policy_window + row.policy_k
    if name == "native" and row.model == "matrixgame":
        return 1
    return np.nan


def _readmit(row) -> bool:
    v = getattr(row, "policy_readmit", False)
    return isinstance(v, (bool, np.bool_)) and bool(v)


def label(row) -> str:
    """Policy kind: `sink_window`, `view_overlap`, `random` (`random2`: policy seed 1), `even`, `stratified`,
    `gap` (coverage spreads), "_scene" for per-scene draws, "_k<k>" for a coverage split with window != k (stage 10),
    " readmit" for re-admission runs."""
    kind = row.policy_name
    if kind == "view_overlap":
        kind = "random" if getattr(row, "policy_rank", None) == "random" else "view_overlap"
        ps = getattr(row, "policy_policy_seed", None)
        if kind == "random" and ps is not None and pd.notna(ps):
            kind = f"random{int(ps) + 1}"       # draw n = policy seed n - 1 (draw 1: the session seed, 0)
    elif kind == "coverage":
        kind = row.policy_spread
    ps = getattr(row, "policy_per_scene", None)
    if isinstance(ps, (bool, np.bool_)) and ps:
        kind = f"{kind}_scene"
    if row.policy_name == "coverage" and row.policy_window != row.policy_k:
        kind = f"{kind}_k{int(row.policy_k)}"
    return f"{kind} readmit" if _readmit(row) else kind


def session_policy(row) -> str:
    """The policy tag of the session a run reproduces: `sink_window` selects the same chunks with or
    without `readmit` (sink and window are always resident), so its readmit runs repeat the baseline."""
    if row.policy_name == "sink_window" and _readmit(row):
        return row.policy.replace("-readmitTrue", "")
    return row.policy


def boot_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (BOOT, len(x))).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def t_ci(x: np.ndarray) -> tuple[float, float]:
    """Student t 95% CI of the mean."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = T975.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def interval(x: np.ndarray, ci: str = "boot") -> tuple[float, float]:
    """95% CI of the mean over scenes: `boot` (percentile bootstrap) or `t`."""
    return {"boot": boot_ci, "t": t_ci}[ci](x)


def prefixes(workloads: str | list[str]) -> tuple[str, ...]:
    """A workload set: one name prefix or a list of them (stage 15: `[rq2_oab, rq3_oab]`, all 20 out-and-back scenes)."""
    return (workloads,) if isinstance(workloads, str) else tuple(workloads)


def set_name(workloads: str | list[str]) -> str:
    return " + ".join(dict.fromkeys(SETS.get(w, w) for w in prefixes(workloads)))


def prepare(f: pd.DataFrame, workloads: str | list[str] = "rq2_loop", models: list[str] = MODELS) -> pd.DataFrame:
    f = f[f.model.isin(models) & f.workload.str.startswith(prefixes(workloads)) & (f["mode"] == "clean")].copy()
    if f.empty:
        return f
    runs = f.drop_duplicates("policy").set_index("policy")
    f["budget"] = f.policy.map({p: budget(r) for p, r in zip(runs.index, runs.itertuples())})
    f["kind"] = f.policy.map({p: label(r) for p, r in zip(runs.index, runs.itertuples())})
    return f


def complete_policies(f: pd.DataFrame, seeds: list[int] | None = None) -> pd.DataFrame:
    """Only the policies run on every scene the model has in the set, so every summary row and paired difference of
    a model is over the same scenes (stage 15: the rq2_sweep budgets exist for 5 of the 20 out-and-back scenes in
    `baseline_runs`, the other 15 come with the runs; a set still being run shows only its finished policies)."""
    if f.empty:
        return f
    # a session = (scene, seed): with several seeds (stage 16) a policy must have every seed of every scene; `seeds`:
    # the seeds expected (a seed with no runs yet then leaves no policy, rather than the others standing in for it)
    sess = f.workload + "/" + f.seed.astype(str) if "seed" in f else f.workload
    n = sess.groupby(f.model).transform("nunique")
    if seeds is not None:
        n = f.groupby("model").workload.transform("nunique") * len(seeds)
    return f[sess.groupby([f.model, f.policy]).transform("nunique") == n]


def common_chunks(f: pd.DataFrame) -> pd.DataFrame:
    """Only the chunks every scene of the set has, per model, so every scene mean and per-chunk mean covers the same
    chunks (the loops save every chunk; on 3 of the out-and-back scenes the turnaround chunk 140 has no keyframe)."""
    if f.empty:
        return f
    n = f.groupby("model").workload.transform("nunique")
    have = f.groupby(["model", "chunk"]).workload.transform("nunique")
    return f[have == n]


def scene_means(f: pd.DataFrame, first: int) -> pd.DataFrame:
    """Per scene the mean LPIPS from chunk `first` on; with several seeds, the mean over seeds of the per-seed means."""
    g = f[f.chunk >= first]
    keys = ["model", "kind", "policy", "budget", "workload"]
    if "seed" in g and g.seed.nunique() > 1:
        g = g.groupby([*keys, "seed"], dropna=False).lpips.mean().reset_index()
    return g.groupby(keys, dropna=False).lpips.mean().reset_index()


def equivalent_budget(summ: pd.DataFrame) -> pd.Series:
    """For phase B rows: the `sink_window` budget with the same mean LPIPS, interpolated in log2 budget
    between neighbouring `sink_window` budgets (NaN outside the curve or where it isn't monotone)."""
    out = pd.Series(np.nan, index=summ.index)
    for model, s in summ.groupby("model"):
        sw = s[s.kind == "sink_window"].dropna(subset=["budget"]).sort_values("budget")
        x, y = np.log2(sw.budget.values), sw.lpips_mean.values
        if len(sw) < 2 or np.any(np.diff(y) >= 0):
            continue
        for i, r in s[s.kind.isin(PHASE_B)].iterrows():
            if y[-1] <= r.lpips_mean <= y[0]:
                out[i] = 2 ** np.interp(-r.lpips_mean, -y, x)
    return out


def summary(f: pd.DataFrame, sm: pd.DataFrame, onset_lpips: float, ci: str = "boot") -> pd.DataFrame:
    on = f[f.lpips > onset_lpips].groupby(["model", "policy", "workload"]).chunk.min()
    rows = []
    for (model, kind, pol, b), g in sm.groupby(["model", "kind", "policy", "budget"], dropna=False):
        lo, hi = interval(g.lpips.values, ci)
        o = on.reindex(pd.MultiIndex.from_product([[model], [pol], g.workload]))
        rows.append({"model": model, "kind": kind, "policy": pol, "budget": b, "scenes": len(g),
                     "lpips_mean": g.lpips.mean(), "ci_lo": lo, "ci_hi": hi,
                     "q25": g.lpips.quantile(.25), "q75": g.lpips.quantile(.75),
                     "onset_median": float(np.nanmedian(o.values)) if o.notna().any() else np.nan,
                     "scenes_diverged": int(o.notna().sum())})
    return pd.DataFrame(rows).sort_values(["model", "kind", "budget"])


def pairs(sm: pd.DataFrame, ci: str = "boot") -> pd.DataFrame:
    """Paired (per scene) differences: neighbouring sink_window budgets, phase B policies vs sink_window at
    the same budget, every pair of phase B kinds with the same budget and re-admission setting, and
    re-admission vs irreversible, and the irreversible spread rule `gap` vs every re-admission kind at the same
    budget (and `gap_scene`, stage 8), and `gap` / `gap_scene` (and the stage 10 splits) vs `sink_window` at the
    next larger budget (one doubling up, stage 9). diff = a - b; negative = a closer to the reference."""
    rows = []
    for model, d in sm.groupby("model"):
        piv = d.pivot_table(index="workload", columns=["kind", "budget"], values="lpips")
        for a, b in comparisons(piv):
            x = (piv[a] - piv[b]).dropna()
            lo, hi = interval(x.values, ci)
            rows.append({"model": model, "a": f"{a[0]} {a[1]:g}", "b": f"{b[0]} {b[1]:g}", "scenes": len(x),
                         "diff_mean": x.mean(), "ci_lo": lo, "ci_hi": hi, "a_closer": int((x < 0).sum())})
    return pd.DataFrame(rows)


def comparisons(piv: pd.DataFrame) -> list[tuple[tuple, tuple]]:
    """The (a, b) column pairs of `pairs` for a scene x (kind, budget) pivot; adds the `random 1-2 mean` columns to
    `piv` where both random draws are there."""
    sw = sorted(b for k, b in piv.columns if k == "sink_window")
    comps = [(("sink_window", a), ("sink_window", b)) for a, b in zip(sw, sw[1:])]
    comps += [((k, b), ("sink_window", b)) for k, b in piv.columns
              if k in PHASE_B and ("sink_window", b) in piv.columns]
    comps += [((k, b), (k2, b)) for i, k in enumerate(PHASE_B) for k2 in PHASE_B[i + 1:]
              for b in sorted({b for kk, b in piv.columns if kk == k})
              if k.endswith(" readmit") == k2.endswith(" readmit") and (k2, b) in piv.columns]
    comps += [((k, b), (k.removesuffix(" readmit"), b)) for k, b in piv.columns    # re-admission vs irreversible
              if k.endswith(" readmit") and (k.removesuffix(" readmit"), b) in piv.columns]
    comps += [((g, b), (k, b)) for g in GAP for k, b in piv.columns                      # irreversible spread
              if k.endswith(" readmit") and (g, b) in piv.columns]                         # vs re-admission
    comps += [((g, b), ("sink_window", nb)) for g in GAP                                 # spread rule vs
              for b in sorted({b for k, b in piv.columns if k == g})                        # sink_window one
              for nb in [min((x for x in sw if x > b), default=None)] if nb is not None]  # doubling up
    for r in ("", " readmit"):     # with two random draws: every other kind vs their per-scene mean
        for b in sorted({b for k, b in piv.columns if k == f"random{r}"}):
            if (f"random2{r}", b) in piv.columns:
                mean = (f"random 1-2 mean{r}", b)
                piv[mean] = (piv[(f"random{r}", b)] + piv[(f"random2{r}", b)]) / 2
                comps += [((k, b), mean) for k in PHASE_B if (k.endswith(" readmit") == bool(r) or k.startswith("gap"))
                          and not k.startswith("random") and (k, b) in piv.columns]
    return comps


def seed_table(f: pd.DataFrame, first: int, ci: str = "boot") -> pd.DataFrame:
    """Stage 16, with two or more seeds: per policy (`b` empty) and per paired difference of `pairs`, chunks `first`..
    end, the mean per seed, the mean over seeds (CI over scenes; as in `fidelity_pairs.csv`) and the split of one seed's
    per-scene scatter into seed noise and scene effect. With x[s, i] scene i's value under seed s and S seeds:
    `noise_sd` = sqrt(mean over scenes of the variance across seeds), `scene_sd` = sqrt(var over scenes of the seed
    mean - noise var / S) (0 if negative), `noise_share` = noise var / (noise var + scene var), `seed_r` = correlation
    over scenes of the first two seeds, `single_sd` = the SD over scenes of one seed, averaged over seeds."""
    g = f[f.chunk >= first]
    if "seed" not in g or g.seed.nunique() < 2:
        return pd.DataFrame()
    seeds = sorted(g.seed.unique())
    rows = []
    for model, d in g.groupby("model"):
        per = d.groupby(["kind", "budget", "workload", "seed"]).lpips.mean()
        pivs = [per.xs(s, level="seed").unstack(["kind", "budget"]) for s in seeds]
        mean = sum(pivs) / len(pivs)
        comps = [(a, None) for a in mean.columns] + comparisons(mean)
        for p in pivs:
            comparisons(p)     # the same derived columns
        for a, b in comps:
            if any(a not in p or (b is not None and b not in p) for p in pivs):
                continue
            xs = pd.concat([p[a] - (p[b] if b is not None else 0) for p in pivs], axis=1, keys=seeds).dropna()
            if len(xs) < 2:
                continue
            xbar = xs.mean(1)
            lo, hi = interval(xbar.values, ci)
            noise = float(xs.var(1, ddof=1).mean())
            scene = max(float(xbar.var(ddof=1)) - noise / len(seeds), 0.0)
            row = {"model": model, "a": f"{a[0]} {a[1]:g}", "b": "" if b is None else f"{b[0]} {b[1]:g}",
                   "scenes": len(xs), "seeds": len(seeds)}
            for s, c in zip(seeds, xs.columns):
                row[f"mean_seed{s}"] = xs[c].mean()
                if b is not None:
                    row[f"a_closer_seed{s}"] = int((xs[c] < 0).sum())
            row.update({"mean": xbar.mean(), "ci_lo": lo, "ci_hi": hi})
            if b is not None:
                row["a_closer"] = int((xbar < 0).sum())
            row.update({"single_sd": float(xs.std(0, ddof=1).mean()), "noise_sd": np.sqrt(noise),
                        "scene_sd": np.sqrt(scene), "noise_share": noise / (noise + scene) if noise + scene else np.nan,
                        "seed_r": float(np.corrcoef(xs.iloc[:, 0], xs.iloc[:, 1])[0, 1])
                        if (xs.iloc[:, :2].std(0) > 0).all() else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def split_window(kind: str, b: float) -> float | None:
    """The window length w of a point on the split curve at budget b: `sink_window` 1 + w, the irreversible per-scene
    `gap` splits 1 + w + k (`gap_scene` w = k, `gap_scene_k<k>`); None for every other kind."""
    if kind == "sink_window":
        return b - 1
    if kind == "gap_scene":
        return (b - 1) / 2
    if kind.startswith("gap_scene_k"):
        return b - 1 - int(kind.removeprefix("gap_scene_k"))
    return None


def window_slopes(sm: pd.DataFrame, ci: str = "boot") -> pd.DataFrame:
    """Per model and budget with >= 3 points on the split curve (`split_window`), at least 2 of them `gap` splits:
    per scene the least-squares slope of LPIPS on the window length, mean and CI over scenes, scenes negative."""
    rows = []
    for (model, b), d in sm.groupby(["model", "budget"]):
        d = d.assign(w=[split_window(k, b) for k in d.kind]).dropna(subset=["w"])
        if d.kind.nunique() < 3 or d[d.kind != "sink_window"].kind.nunique() < 2:
            continue
        piv = d.pivot_table(index="workload", columns="w", values="lpips").dropna()
        w = piv.columns.values.astype(float)
        wc = w - w.mean()
        slope = piv.values @ wc / (wc ** 2).sum()
        lo, hi = interval(slope, ci)
        rows.append({"model": model, "budget": b, "windows": "/".join(f"{x:g}" for x in sorted(w)), "scenes": len(piv),
                     "slope_mean": slope.mean(), "ci_lo": lo, "ci_hi": hi, "negative": int((slope < 0).sum()),
                     "span_mean": slope.mean() * (w.max() - w.min())})
    return pd.DataFrame(rows)


def chunk_diffs(f: pd.DataFrame, kinds: list[str] = PHASE_B, base: str = "sink_window",
                ci: str = "boot") -> pd.DataFrame:
    """Per chunk: paired (per scene) LPIPS difference of each of `kinds` to `base` at the same budget, mean
    and 95% CI over scenes."""
    rows = []
    for (model, kind, b), g in f[f.kind.isin(kinds) & (f.kind != base)].groupby(["model", "kind", "budget"]):
        sw = f[(f.model == model) & (f.kind == base) & (f.budget == b)]
        if sw.empty:
            continue
        d = (g.pivot_table(index="chunk", columns="workload", values="lpips")
             - sw.pivot_table(index="chunk", columns="workload", values="lpips"))
        for c, x in d.iterrows():
            lo, hi = interval(x.values, ci)
            rows.append({"model": model, "kind": kind, "budget": b, "chunk": c, "diff_mean": x.mean(),
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def split_repeats(new: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`new` without the sessions `base` also has (model, workload, policy, seed), and those sessions'
    rows scored against their own copy in `base` (the regression check)."""
    if new.empty or base.empty:
        return new, new.iloc[:0]
    runs = new.drop_duplicates("policy")
    sess = new.policy.map({r.policy: session_policy(r) for r in runs.itertuples()})
    key = pd.MultiIndex.from_arrays([new.model, new.workload, sess, new.seed])
    rep = key.isin(base.set_index(["model", "workload", "policy", "seed"]).index)
    same = new.ref.str.split("/").str[0].eq(base.experiment.iloc[0]) & (new.ref_policy == sess)
    return new[~rep], new[rep & same]


def regression_table(reg: pd.DataFrame) -> pd.DataFrame:
    if reg.empty:
        return reg
    return reg.groupby(["model", "workload", "policy", "ref"]).agg(
        chunks=("chunk", "nunique"), lpips_mean=("lpips", "mean"), lpips_max=("lpips", "max"),
        identical=("psnr", lambda p: float(np.isinf(p).mean())), psnr_min=("psnr", "min")).reset_index()


def _trace_kinds(t: pd.DataFrame, workloads: str | list[str] = "rq2_loop", models: list[str] = MODELS) -> pd.DataFrame:
    t = t[t.model.isin(models) & t.workload.str.startswith(prefixes(workloads)) & (t["mode"] == "clean")].copy()
    runs = t.drop_duplicates("policy").set_index("policy")
    t["budget"] = t.policy.map({p: budget(r) for p, r in zip(runs.index, runs.itertuples())})
    t["kind"] = t.policy.map({p: label(r) for p, r in zip(runs.index, runs.itertuples())})
    return t


def earlier_same_pose(workload: str, min_gap: int = SAME_POSE_MIN_GAP) -> dict[int, list[int]]:
    """{chunk c: the chunks >= `min_gap` earlier with c's commanded end pose}, from the workload's revisit pairs."""
    out: dict[int, list[int]] = {}
    for a, b in Workload.load(workload_path(workload)).revisit_pairs:
        if abs(b - a) >= min_gap:
            out.setdefault(max(a, b), []).append(min(a, b))
    return {c: sorted(v) for c, v in out.items()}


def revisit_stats(kept, earlier: list[int]) -> tuple[bool, bool, float]:
    """For one chunk with earlier same-pose chunks `earlier`: does the kept set hold one of them, one within
    ±2 chunks of one, and the distance (chunks) from the nearest of them to the nearest kept chunk."""
    k = np.asarray(kept)
    d = np.abs(np.asarray(earlier)[:, None] - k[None, :]).min(1)
    return bool((d == 0).any()), bool((d <= 2).any()), float(d.min())


def slots_table(t: pd.DataFrame, late_from: int, lap: int | None = LAP) -> pd.DataFrame:
    """What the k extra slots hold from chunk `late_from` on (`extra.ctx_chunks`; the k slots = kept chunks
    other than chunk 0 and the window c-w..c-1): median age, share of chunks whose kept set holds c-20 (the
    same commanded view one lap back), any of c-22..c-18, c-40 (`lap`, loops); with `lap` None instead, over
    chunks with a same-pose chunk >= 16 chunks earlier (`earlier_same_pose`), the share keeping one of them, one
    within ±2, and the mean distance from the nearest of them to the kept set; how well the kept set covers the history
    (mean over past chunks j < c of the distance, in chunks, to the nearest kept chunk; 0 = full history);
    and, for re-admission runs, chunks restored from host memory per chunk."""
    rows = []
    t = t[t.kind.isin(PHASE_B) & (t.chunk_idx >= late_from) & t.ctx_chunks.notna()]
    same_pose = {w: earlier_same_pose(w) for w in t.workload.unique()} if lap is None else {}
    for (model, kind, b), g in t.groupby(["model", "kind", "budget"]):
        w = int(g.policy_window.iloc[0])
        ages, lap1, near, lap2, back, dist, n, rev = [], 0, 0, 0, [], [], 0, []
        for wl, c, kept, re in zip(g.workload, g.chunk_idx, g.ctx_chunks, g.get("readmitted", [None] * len(g))):
            extra = [j for j in kept if j != 0 and j < c - w]
            ages += [c - j for j in extra]
            dist.append(np.abs(np.arange(c)[:, None] - np.asarray(kept)[None, :]).min(1).mean())
            if lap is not None:
                lap1 += (c - lap) in kept
                near += any(c - lap + d in kept for d in range(-2, 3))
                lap2 += (c - 2 * lap) in kept
            elif c in same_pose[wl]:
                rev.append(revisit_stats(kept, same_pose[wl][c]))
            if isinstance(re, list):
                back.append(len(re))
            n += 1
        row = {"model": model, "kind": kind, "budget": b, "runs": g.workload.nunique(), "chunks": n,
               "k_age_median": float(np.median(ages)) if ages else np.nan}
        if lap is not None:
            row.update({f"keeps_c-{lap}": lap1 / n, f"keeps_c-{lap + 2}..c-{lap - 2}": near / n,
                        f"keeps_c-{2 * lap}": lap2 / n})
        else:
            r = np.array(rev, float).reshape(-1, 3)
            row.update({"revisit_chunks": len(r), "keeps_same_pose": r[:, 0].mean(),
                        "keeps_same_pose±2": r[:, 1].mean(), "same_pose_dist_mean": r[:, 2].mean()})
        row.update({"dist_to_kept_mean": float(np.mean(dist)),
                    "readmitted_per_chunk": float(np.mean(back)) if back else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def cost_table(t: pd.DataFrame) -> pd.DataFrame:
    """Cost per policy kind and budget: KV bytes and host-held K/V at the last chunk, peak GPU memory and
    process RSS (max over chunks), median chunk time over chunks 2-60 (0-1 hold the VAE compile), and the
    re-admission `kv_swap` time (all of apply_policy: D2H offload of chunks evicted for the first time,
    compaction, H2D restore). `kv_swap` is split by least squares over chunks 2-60 into a fixed part and
    ms per chunk offloaded / restored (offloaded = growth of host_kv_bytes in chunk-size units)."""
    rows = []
    gib = 2 ** 30
    for (model, kind, b), g in t.groupby(["model", "kind", "budget"], dropna=False):
        last = g[g.chunk_idx == g.chunk_idx.max()]
        steady = g[g.chunk_idx >= 2]
        row = {"model": model, "kind": kind, "budget": b, "runs": g.workload.nunique(),
               "kv_gib_last": last.kv_bytes.mean() / gib, "peak_gib_max": g.mem_peak_bytes.max() / gib,
               "chunk_ms_median": steady.t_chunk_ms.median()}
        if "t_kv_swap_ms" in g and g.t_kv_swap_ms.notna().any():
            g = g.sort_values(["workload", "chunk_idx"])
            grow = g.groupby("workload").host_kv_bytes.diff().fillna(g.host_kv_bytes)
            unit = grow[grow > 0].min()
            st = g.assign(n_out=(grow / unit).round(), n_in=g.readmitted.map(len))[g.chunk_idx >= 2]
            X = np.c_[np.ones(len(st)), st.n_out, st.n_in]
            coef = np.linalg.lstsq(X, st.t_kv_swap_ms.values, rcond=None)[0]
            row.update({"kv_swap_ms_median": st.t_kv_swap_ms.median(), "kv_swap_ms_p95": st.t_kv_swap_ms.quantile(.95),
                        "kv_swap_ms_max": st.t_kv_swap_ms.max(),
                        "kv_swap_share_median": (st.t_kv_swap_ms / st.t_chunk_ms).median(),
                        "offloaded_per_chunk": st.n_out.mean(), "restored_per_chunk": st.n_in.mean(),
                        "swap_fixed_ms": coef[0], "ms_per_offload": coef[1], "ms_per_restore": coef[2],
                        "chunk_mib": unit / 2 ** 20,
                        "d2h_gbps": unit / coef[1] / 1e6 if coef[1] > 0 else np.nan,
                        "h2d_gbps": unit / coef[2] / 1e6 if coef[2] > 0 else np.nan,
                        "host_kv_gib_last": last.host_kv_bytes.mean() / gib,
                        "host_rss_gib_max": g.host_rss_bytes.max() / gib})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "budget", "kind"])


def floor_table(root: Path) -> pd.DataFrame:
    f = load_fidelity(root) if root.exists() else pd.DataFrame()
    if f.empty:
        return f
    f = f[f.model.isin(MODELS) & (f["mode"] == "instrumented") & (f.ref_seed == f.seed)]
    return f.groupby("model").agg(runs=("workload", "nunique"), lpips_mean=("lpips", "mean"),
                                  lpips_max=("lpips", "max"), identical=("psnr", lambda p: float(np.isinf(p).mean())),
                                  psnr_min=("psnr", "min")).reset_index()


def ceiling_rows(f: pd.DataFrame, workloads: str | list[str] = "rq2_loop", models: list[str] = MODELS) -> pd.DataFrame:
    """The ceiling runs' fidelity rows: the reference policy with another seed, scored against the
    reference's own seed (an independent session). The workload set, clean."""
    ref = f.model.map(REF_POLICY)
    return f[(f.policy == ref) & (f.ref_policy == ref) & (f.ref_seed != f.seed) & (f["mode"] == "clean")
             & f.workload.str.startswith(prefixes(workloads)) & f.model.isin(models)]


def ceiling_table(c: pd.DataFrame, first: int, last: int = N_CHUNKS - 1, ci: str = "boot") -> pd.DataFrame:
    """Per model: the scene-mean LPIPS of the ceiling runs over chunks `first`-`last` (mean, CI over scenes)."""
    rows = []
    for model, g in c[c.chunk >= first].groupby("model"):
        x = g.groupby("workload").lpips.mean()
        lo, hi = interval(x.values, ci)
        rows.append({"chunks": f"{first}-{last}", "model": model, "scenes": len(x), "lpips_mean": x.mean(),
                     "ci_lo": lo, "ci_hi": hi, "q25": x.quantile(.25), "q75": x.quantile(.75),
                     "psnr_mean": g.psnr.mean()})
    return pd.DataFrame(rows)


def _shade(color: str, t: float) -> tuple:
    """`color` mixed toward the surface: t = 1 full color, 0 surface."""
    c, s = np.array(to_rgb(color)), np.array(to_rgb(SURFACE))
    return tuple(s + (c - s) * (0.25 + 0.75 * t))


def _kind_style(kind: str, budget: float | None = None) -> tuple:
    """(marker, x nudge, dash, re-admission?) of a phase B kind (at `budget`, if `NUDGE_AT` moves it there)."""
    base = kind.removesuffix(" readmit")
    marker, dx, dash = KIND_STYLE[base]
    dx = NUDGE_AT.get((base, budget), dx)
    readmit = kind.endswith(" readmit")
    return marker, dx * NUDGE_READMIT ** (np.sign(np.log(dx)) if readmit else 0), dash, readmit


def _diff_panel(ax, c: pd.DataFrame, model: str, late_from: int, title: str, last: int = N_CHUNKS - 1) -> None:
    """Per-chunk paired Δ lines with CI bands: irreversible kinds in the model's shades (darker = larger
    budget), re-admission kinds in ink; dash by kind."""
    style.panel_title(ax, title)
    if c.empty:
        ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", color=TEXT_2)
    budgets = sorted(c.budget.unique())
    for kind in PHASE_B:
        _, _, dash, readmit = _kind_style(kind)
        for i, b in enumerate(budgets):
            g = c[(c.kind == kind) & (c.budget == b)].sort_values("chunk")
            if g.empty:
                continue
            col = TEXT if readmit else _shade(MODEL_COLORS[model], (i + 1) / len(budgets))
            ax.fill_between(g.chunk, g.ci_lo, g.ci_hi, color=col, alpha=0.14, linewidth=0)
            ax.plot(g.chunk, g.diff_mean, color=col, linestyle=dash, linewidth=1.6)
            ax.annotate(f"{b:g}", (g.chunk.iloc[-1], g.diff_mean.iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=TEXT_2, va="center")
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.axvline(late_from, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
    ax.set_xlim(0, last + 4)
    ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Δ LPIPS (negative = closer to reference)", fontsize=9, color=TEXT_2)


def plot(f: pd.DataFrame, summ: pd.DataFrame, floor: pd.DataFrame, ceil: pd.DataFrame, ceil_late: pd.DataFrame,
         cd: pd.DataFrame, cr: pd.DataFrame, common_from: int, late_from: int, title: str, out: Path,
         ci: str = "boot") -> Path:
    """`summ`: the late window's summary. `ceil`: ceiling fidelity rows; `ceil_late`: their late-window table.
    `cd`: per-chunk phase B differences to `sink_window` (third row, if any); `cr`: re-admission kinds minus
    `random readmit` (fourth row, if any)."""
    last = int(f.chunk.max())
    ci_name = {"boot": "95% CI", "t": "95% t CI"}[ci]
    models = [m for m in MODELS if m in set(f.model)]
    rows = 2 + bool(len(cd)) + bool(len(cr))
    # one model: wider than one 5.4" column so the two-column legend fits (the title then breaks, below)
    fig, axes = style.subplots(rows, len(models), figsize=(max(5.4 * len(models), 8.0), 4.1 * rows), squeeze=False)
    ceil_style = {"color": TEXT_2, "linewidth": 1.4, "linestyle": (0, (4, 2))}
    for j, model in enumerate(models):
        d, s = f[f.model == model], summ[summ.model == model]
        sw = sorted(s[s.kind == "sink_window"].budget.dropna())
        ax = axes[0, j]
        style.panel_title(ax, f"{SHORT[model]} · LPIPS to reference per chunk, sink_window")
        for i, b in enumerate(sw):
            g = d[(d.kind == "sink_window") & (d.budget == b)]
            m = g.groupby(["chunk", "workload"]).lpips.mean().groupby("chunk").mean()
            ax.plot(m.index, m.values, color=_shade(MODEL_COLORS[model], (i + 1) / len(sw)), **LINE)
            ax.annotate(f"{b:g}", (m.index[-1], m.values[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=TEXT_2, va="center")
        cm = ceil[ceil.model == model]
        if len(cm):
            m = cm.groupby(["chunk", "workload"]).lpips.mean().groupby("chunk").mean()
            ax.plot(m.index, m.values, **ceil_style)
        for c in (common_from, late_from):
            ax.axvline(c, color=TEXT_2, linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlim(0, last + 4)
        ax.set_xlabel("Chunk", fontsize=9, color=TEXT_2)
        ax.set_ylabel("LPIPS to reference (scene mean)", fontsize=9, color=TEXT_2)

        ax = axes[1, j]
        style.panel_title(ax, f"{SHORT[model]} · mean over chunks {late_from}-{last} vs past chunks kept")
        p = s[s.kind == "sink_window"].sort_values("budget")
        ax.fill_between(p.budget, p.q25, p.q75, color=_shade(MODEL_COLORS[model], 0.15), linewidth=0)
        ax.plot(p.budget, p.lpips_mean, color=MODEL_COLORS[model], marker="o", markersize=4, **LINE)
        ax.errorbar(p.budget, p.lpips_mean, yerr=[p.lpips_mean - p.ci_lo, p.ci_hi - p.lpips_mean],
                    color=MODEL_COLORS[model], linestyle="none", capsize=3, linewidth=1.2)
        for kind in PHASE_B:
            q = s[s.kind == kind]
            if len(q):    # nudged apart in x so the CIs don't overlap the sink_window point; readmit hollow
                marker, _, _, readmit = _kind_style(kind)
                dx = np.array([_kind_style(kind, b)[1] for b in q.budget])
                ax.errorbar(q.budget * dx, q.lpips_mean, yerr=[q.lpips_mean - q.ci_lo, q.ci_hi - q.lpips_mean],
                            color=TEXT, marker=marker, markersize=6, linestyle="none", capsize=3,
                            markerfacecolor=SURFACE if readmit else TEXT)
        if len(floor) and model in set(floor.model):
            ax.axhline(floor[floor.model == model].lpips_mean.iloc[0], color=TEXT_2, linewidth=1,
                       linestyle=(0, (1, 2)))
        if len(ceil_late) and model in set(ceil_late.model):
            ax.axhline(ceil_late[ceil_late.model == model].lpips_mean.iloc[0], **ceil_style)
        ax.set_xscale("log", base=2)
        ticks = sorted({*sw, *s[s.kind.isin(PHASE_B)].budget.dropna()})     # budget 25 has no sink_window (stage 19)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{b:g}" for b in ticks])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Past chunks kept (sink + window [+ k])", fontsize=9, color=TEXT_2)
        ax.set_ylabel(f"LPIPS to reference (mean, {ci_name}, IQR band)", fontsize=9, color=TEXT_2)

        r = 2
        if len(cd):
            _diff_panel(axes[r, j], cd[cd.model == model], model, late_from,
                        f"{SHORT[model]} · minus sink_window at the same budget, per chunk", last)
            r += 1
        if len(cr):
            _diff_panel(axes[r, j], cr[cr.model == model], model, late_from,
                        f"{SHORT[model]} · re-admission: minus random readmit, per chunk", last)
    kinds = [k for k in _KINDS if f.kind.isin([k, f"{k} readmit"]).any()]
    names = {"view_overlap": "view_overlap", "random": "random older chunks", "even": "coverage, evenly spaced",
             "stratified": "coverage, random per age stratum", "random2": "random older chunks, 2nd draw",
             "random_scene": "random older chunks, drawn per scene",
             "gap": "coverage, smallest gap evicted", "gap_scene": "coverage, smallest gap evicted, ties per scene",
             "gap_scene_k1": "same, 1 spread slot (1+3+1)", "gap_scene_k3": "same, 3 spread slots (1+1+3)",
             "gap_scene_k4": "same, 4 spread slots (1+12+4)", "gap_scene_k12": "same, 12 spread slots (1+4+12)",
             "gap_scene_k14": "same, 14 spread slots (1+2+14)", "gap_scene_k15": "same, 15 spread slots (1+1+15)",
             "gap_scene_k6": "same, 6 spread slots (1+2+6)", "gap_scene_k30": "same, 30 spread slots (1+2+30)",
             "gap_scene_k2": "same, 2 spread slots (1+6+2)", "gap_scene_k5": "same, 5 spread slots (1+3+5)",
             "gap_scene_k22": "same, 22 spread slots (1+2+22)", "gap_scene_k16": "same, 16 spread slots (1+8+16)",
             "gap_scene_k24": "same, 24 spread slots (1+8+24)", "gap_scene_k28": "same, 28 spread slots (1+4+28)"}
    handles = [plt.Line2D([], [], color=TEXT, **LINE)]
    labels = ["sink_window (darker = more chunks kept)"]
    for k in kinds:
        marker, _, dash, _ = _kind_style(k)
        handles.append(plt.Line2D([], [], color=TEXT, marker=marker, linestyle=dash, linewidth=1.4))
        labels.append(names[k])
    handles.append(plt.Line2D([], [], color=TEXT_2, linewidth=1, linestyle=(0, (1, 2))))
    labels.append(f"floor / chunks {common_from} and {late_from}")
    if len(ceil):
        handles.append(plt.Line2D([], [], **ceil_style))
        labels.append("full history, another seed (seed spread)")
    if f.kind.str.endswith("readmit").any():
        handles.append(plt.Line2D([], [], color=TEXT, marker="D", markerfacecolor=SURFACE, linestyle="none"))
        labels.append("hollow / ink lines: re-admission from host memory")
    if len(models) == 1:   # one column: the title would clip on the right
        title = title.replace(" (", "\n(", 1)
    return style.finish(fig, title, handles, labels, out, ncol=2)


def make(runs: Path, out: Path, baseline_runs: str | None = None, floor_runs: str = "runs/rq3_attention",
         common_from: int = 18, late_from: int = 45, onset_lpips: float = 0.02,
         workloads: str | list[str] = "rq2_loop", lap: int | None = LAP, ci: str = "boot",
         models: list[str] = MODELS, seeds: list[int] = (0,)) -> list[Path]:
    runs = _abs(runs)
    load = lambda r: load_fidelity(r) if r.exists() else pd.DataFrame()
    new = load(runs)
    base = load(_abs(baseline_runs)) if baseline_runs and _abs(baseline_runs) != runs else pd.DataFrame()
    new, reg = split_repeats(new, base)
    f = pd.concat([base, new], ignore_index=True)
    if f.empty:
        return []
    ceil = ceiling_rows(f, workloads, models)
    f = f[(f.ref_seed == f.seed) & (f.ref_policy == f.model.map(REF_POLICY))]    # same-seed reference only
    f = f[f.seed.isin(list(seeds))]
    f = common_chunks(complete_policies(prepare(f, workloads, models), list(seeds)))
    ceil = common_chunks(ceil)
    if f.empty:
        return []
    last = int(f.chunk.max())
    floor = floor_table(_abs(floor_runs))
    summ, prs, ceil_t, seed_t, win_t = [], [], [], [], []
    for first in (common_from, late_from):
        sm = scene_means(f, first)
        s = summary(f, sm, onset_lpips, ci)
        s["equiv_budget"] = equivalent_budget(s)
        ct = ceiling_table(ceil, first, last, ci)
        if len(ct):    # (mean - floor) / (ceiling - floor), same window
            lo = s.model.map(floor.set_index("model").lpips_mean).fillna(0) if len(floor) else 0
            hi = s.model.map(ct.set_index("model").lpips_mean)
            s["norm_mean"] = (s.lpips_mean - lo) / (hi - lo)
            ceil_t.append(ct)
        summ.append(s.assign(chunks=f"{first}-{last}"))
        prs.append(pairs(sm, ci).assign(chunks=f"{first}-{last}"))
        seed_t.append(seed_table(f, first, ci).assign(chunks=f"{first}-{last}"))
        win_t.append(window_slopes(sm, ci).assign(chunks=f"{first}-{last}"))
    lead = lambda d: d[["chunks", *[c for c in d.columns if c != "chunks"]]] if len(d) else d
    summ, prs = lead(pd.concat(summ, ignore_index=True)), lead(pd.concat(prs, ignore_index=True))
    seed_t, win_t = lead(pd.concat(seed_t, ignore_index=True)), lead(pd.concat(win_t, ignore_index=True))
    ceil_t = pd.concat(ceil_t, ignore_index=True) if ceil_t else pd.DataFrame()
    cd = chunk_diffs(f, ci=ci)
    readmit_kinds = [k for k in PHASE_B if k.endswith(" readmit")]
    cr = (pd.concat([chunk_diffs(f, readmit_kinds, b, ci) for b in ("random readmit", "random_scene readmit")],
                    ignore_index=True) if f.kind.isin(readmit_kinds).sum() else pd.DataFrame())
    cr = cr if len(cr) and (cr.kind != "view_overlap readmit").any() else pd.DataFrame()   # only with coverage runs
    t = load_traces(runs) if runs.exists() else pd.DataFrame()
    t = _trace_kinds(t, workloads, models) if len(t) else t
    if len(t):    # the analysed sessions; the reference policy's runs (the ceiling's other seed) and the regression
        ref = t.policy == t.model.map(REF_POLICY)    # repeats count in the cost table
        t = t[(t.seed.isin(list(seeds)) & t.policy.isin(set(f.policy) | set(reg.policy if len(reg) else []))) | ref]
    slots = slots_table(t, late_from, lap) if "ctx_chunks" in t else pd.DataFrame()
    cost = cost_table(t) if len(t) else pd.DataFrame()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for df, name in ((summ, "fidelity_summary.csv"), (prs, "fidelity_pairs.csv"), (floor, "fidelity_floor.csv"),
                     (ceil_t, "fidelity_ceiling.csv"), (regression_table(reg), "fidelity_regression.csv"),
                     (slots, "retention_slots.csv"), (cost, "retention_cost.csv"), (seed_t, "fidelity_seeds.csv"),
                     (win_t, "fidelity_window.csv")):
        if len(df):
            df.to_csv(out / name, index=False, float_format="%.4f")
            written.append(out / name)
    gpu = f.gpu.mode().iloc[0] if f.gpu.notna().any() else "?"
    late = f"{late_from}-{last}"
    scenes = f"{f.workload.nunique()} {set_name(workloads)}"
    if list(seeds) != [0]:     # stage 16; earlier figures are seed 0 and say nothing
        scenes += f", seed{'s' if len(seeds) > 1 else ''} {'+'.join(map(str, seeds))}"
    written.append(plot(f, summ[summ.chunks == late], floor, ceil,
                        ceil_t[ceil_t.chunks == late] if len(ceil_t) else ceil_t, cd, cr, common_from, late_from,
                        f"RQ3 phase B · fidelity to the full-history session ({gpu}, {scenes})", out / "fidelity.png",
                        ci))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3_retention"))
    ap.add_argument("--baseline-runs", default=None)
    ap.add_argument("--floor-runs", default="runs/rq3_attention")
    ap.add_argument("--common-from", type=int, default=18)
    ap.add_argument("--late-from", type=int, default=45)
    ap.add_argument("--workloads", default="rq2_loop", help="workload name prefix(es) of the set analysed, comma-separated")
    ap.add_argument("--models", default=",".join(MODELS), help="models, comma-separated")
    ap.add_argument("--lap", type=int, default=LAP, help="chunks per lap; 0 = no laps (revisit-pair columns)")
    ap.add_argument("--ci", choices=["boot", "t"], default="boot")
    ap.add_argument("--seeds", default="0", help="session seeds analysed, comma-separated (stage 16)")
    args = ap.parse_args()
    for f in make(args.root, args.out, baseline_runs=args.baseline_runs, floor_runs=args.floor_runs,
                  common_from=args.common_from, late_from=args.late_from, workloads=args.workloads.split(","),
                  models=args.models.split(","),
                  lap=args.lap or None, ci=args.ci, seeds=[int(s) for s in args.seeds.split(",")]):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
