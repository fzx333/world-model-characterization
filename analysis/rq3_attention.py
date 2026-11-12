"""RQ3 phase A: where attention mass goes (`configs/experiments/rq3_attention.yaml`).

    python analysis/rq3_attention.py runs/rq3_attention --out figures/rq3
    python scripts/make_figures.py --only rq3

Reads `extra.attn_mass_layer` of the instrumented capture runs (sampled softmax summed per key span,
`wmh/core/attn_mass.py`), one phase (default `denoise`). The runs replay `rq2_sweep` sessions
bit-for-bit, so revisit pairs, LPIPS and the camera scorer's poses come from the matching clean run
under `ref_runs` (same model / workload / policy / seed). make_figures.py only fingerprints `runs`:
rebuild with --force after rescoring `ref_runs` or the HY-World ablation.

Terms. For chunk c being generated, the keys are c itself ("self"), the past chunks in its context
(chunk 0 included) and, for HY-World, the text (label -1). `rel` = a past chunk's mass over the
uniform share of the past-chunk mass, mass_j / (sum_past / n_past) (1 = uniform; chunks have equal
token counts in every model), so contexts of different size compare. Age = c - j. Steady state
(`STEADY`): LingBot / Matrix-Game c >= 33 (LingBot's window is full; Matrix-Game holds 33-60 chunks),
HY-World c >= 6 (retrieval active: chunk 0, 3 recent, 1 retrieved).

  mass_age.png         (1) rel vs age per model (scene mean, band = scene IQR); chunk 0's rel vs its age;
                       self / chunk 0 / text / other-past mass vs chunk.
  mass_layer_age.png   (1) layer x age heatmap of rel (log2, diverging around uniform), chunk 0 first.
  concentration.png    (2) share of the past-chunk mass a budget of k past chunks covers: oracle
                       top-k (per chunk, by layer-mean mass, as an attention-guided policy could at
                       best pick with the full history in view) vs sink + k-1 most recent
                       (`sink_window`); second row: per-layer k for 90% coverage.
  mass_overlap.png     (3) mass vs view overlap at fixed age: log2 rel minus the mean log2 rel of
                       same-age keys in the same run, by FOV overlap of the two chunks' end poses.
                       Poses: LingBot = camera scorer's estimate (rotation loops only), HY-World =
                       its own commanded path (it follows commands), Matrix-Game = canonical
                       command (its camera is not measured: unverified).
  revisit_mass.png     (4) mass on a revisit's first-view chunk vs its same-gap phase-matched
                       control pairs (`revisit_control` in the ref run's eval.json), and
                       revisit - control LPIPS against that mass ratio.
  hy_roles.png         (5) HY-World mass per context role (text, chunk 0, recent, retrieved, self),
                       per layer, next to the context ablation's main effects
                       (`ablation` csv from analysis/hy_ablation.py).
  *.csv                the numbers behind each figure; retrieval_check.csv: this script's port of
                       HY-World's FOV overlap + commanded poses, re-running upstream's retrieval
                       choice against the chunks the runs actually retrieved (validates item 3's
                       HY-World overlap).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import style
from load import load_traces
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from rq2_pareto import MODEL_COLORS
from style import LINE, SERIES, TEXT, TEXT_2

from wmh.config import PROJECT_ROOT, workload_path
from wmh.eval.camera import rotation_only
from wmh.workloads.camera import _move_vec
from wmh.workloads.schema import Workload

MODELS = ["lingbot", "matrixgame", "hyworld"]
NAMES = {"lingbot": "LingBot (sink 1 + window 32)", "matrixgame": "Matrix-Game (full)",
         "hyworld": "HY-World (native retrieval)"}
SHORT = {"lingbot": "LingBot", "matrixgame": "Matrix-Game", "hyworld": "HY-World"}
STEADY = {"lingbot": 33, "matrixgame": 33, "hyworld": 6}
AGE_BINS = [1, 2, 3, 5, 9, 17, 33, 61]          # [left, right): 1, 2, 3-4, 5-8, 9-16, 17-32, 33-60
FOV_DEG = (90.0, 60.0)       # LingBot 2*atan(416/416) x 2*atan(240/416); HY-World 89.4 x 58.2
POINTS_RADIUS = 8.0          # HY-World retrieval's Monte-Carlo sphere and distance cut
HY_RETRIEVAL_FOV = (60.0, 35.0)
MIN_SCENES = 10             # age points (mass_age.png) need this many scenes; HY-World retrieved ages are sparse
MIN_BIN_KEYS = 50           # overlap bins (mass_overlap.png) need this many keys
HY_FORWARD, HY_TURN, HY_LATENTS = 0.08, np.deg2rad(3), 4    # wmh/adapters/hyworld.py
DIVERGING = LinearSegmentedColormap.from_list(
    "rel", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2a3a3", "#e34948", "#8f1f1f"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"])


# ---------------------------------------------------------------- mass table

def mass_table(traces: pd.DataFrame, phase: str) -> tuple[pd.DataFrame, dict]:
    """One row per (run, chunk c, key j): mass (layer mean), role, age, rel. Also returns
    {(model, workload, c): (keys, [n_keys, n_layers] array)} for per-layer work."""
    rows, layers = [], {}
    for r in traces.itertuples():
        ex = r.extra if isinstance(r.extra, dict) else {}
        lay = (ex.get("attn_mass_layer") or {}).get(phase)
        if not lay:
            continue
        c = int(r.chunk_idx)
        keys = sorted(int(k) for k in lay)
        arr = np.array([lay[str(k)] for k in keys], dtype=float)        # [keys, layers]
        layers[(r.model, r.workload, c)] = (keys, arr)
        mean = arr.mean(1)
        past = [i for i, k in enumerate(keys) if 0 <= k < c]
        p_sum = mean[past].sum() if past else np.nan
        for i, k in enumerate(keys):
            role = "text" if k < 0 else "self" if k == c else "past"
            rows.append((r.model, r.workload, r.policy, c, k, role, c - k if k >= 0 else -1, mean[i],
                         len(past), p_sum))
    df = pd.DataFrame(rows, columns=["model", "workload", "policy", "chunk", "key", "role", "age", "mass",
                                     "n_past", "past_sum"])
    df["rel"] = np.where(df.role == "past", df.mass / (df.past_sum / df.n_past), np.nan)
    return df, layers


def _steady(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.chunk >= df.model.map(STEADY)]


def _scene_stats(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    """Mean per scene, then mean / quartiles across scenes."""
    s = df.groupby(by + ["workload"])[col].mean().reset_index()
    return s.groupby(by)[col].agg(mean="mean", q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75),
                                  scenes="count").reset_index()


# ---------------------------------------------------------------- poses and view overlap

def _hy_trajectory():
    """Upstream's `generate_camera_trajectory_local` (numpy only), loaded by file path so the
    hyvideo package (torch) isn't imported."""
    path = PROJECT_ROOT / "third_party" / "HY-World" / "hyvideo" / "generate_custom_trajectory.py"
    spec = importlib.util.spec_from_file_location("hy_traj", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_camera_trajectory_local


def hy_latent_poses(chunk_actions: list[dict]) -> np.ndarray:
    """HY-World's commanded c2w per latent frame (4 per chunk), as `canonical_motions` +
    upstream's integrator in wmh/adapters/hyworld.py build them."""
    motions = []
    for c, a in enumerate(chunk_actions):
        right, fwd = _move_vec(a.get("move", "none"))
        m = {}
        if fwd:
            m["forward"] = HY_FORWARD * np.sign(fwd)
        if right:
            m["right"] = HY_FORWARD * np.sign(right)
        if a.get("yaw", 0.0):
            m["yaw"] = HY_TURN * np.sign(a["yaw"])
        if a.get("pitch", 0.0):
            m["pitch"] = HY_TURN * np.sign(a["pitch"])
        motions += [m] * (HY_LATENTS - 1 if c == 0 else HY_LATENTS)
    return np.stack(_hy_trajectory()(motions))


def _rot(yaw: float, pitch: float) -> np.ndarray:
    """As analysis/load.py load_camera: yaw + = right, pitch + = up, OpenCV axes."""
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Ry @ Rx


def chunk_poses(model: str, wl: Workload, ref_eval: dict) -> tuple[np.ndarray | None, str]:
    """Chunk-end c2w poses used for view overlap, and where they come from."""
    if model == "hyworld":
        return hy_latent_poses(wl.chunk_actions)[HY_LATENTS - 1::HY_LATENTS], "commanded (HY-World path)"
    if model == "lingbot":
        cam = ref_eval.get("camera")
        if not cam:
            return None, "none (translation loop: camera not measured)"
        poses = np.tile(np.eye(4), (len(cam["chunk_end_frame"]), 1, 1))
        for c, f in enumerate(cam["chunk_end_frame"]):
            poses[c, :3, :3] = _rot(cam["frame_yaw"][f], cam["frame_pitch"][f])
        return poses, "estimated (camera scorer)"
    return np.array(wl.poses, dtype=float).reshape(-1, 4, 4), "commanded (canonical; camera not measured)"


def sphere_points(n: int = 20000, radius: float = POINTS_RADIUS, seed: int = 0) -> np.ndarray:
    """Uniform in a ball, like upstream `generate_points_in_sphere`."""
    rng = np.random.default_rng(seed)
    r = radius * rng.random(n) ** (1 / 3)
    phi, cos_t = 2 * np.pi * rng.random(n), 1 - 2 * rng.random(n)
    sin_t = np.sqrt(1 - cos_t ** 2)
    return np.stack([r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t], 1)


def _in_fov(vec: np.ndarray, yaw: np.ndarray, pitch: np.ndarray, fov: tuple[float, float]) -> np.ndarray:
    az = np.degrees(np.arctan2(vec[..., 0], vec[..., 2]))
    el = np.degrees(np.arctan2(vec[..., 1], np.hypot(vec[..., 0], vec[..., 2])))
    da = np.remainder(az - yaw + 180, 360) - 180
    de = np.remainder(el - pitch + 180, 360) - 180
    return (np.abs(da) < fov[0] / 2) & (np.abs(de) < fov[1] / 2)


def fov_overlap(cur: np.ndarray, hist: np.ndarray, pts: np.ndarray, fov=FOV_DEG) -> np.ndarray:
    """Upstream HY-World `calculate_fov_overlap_similarity`, vectorized over `hist` [n, 4, 4]
    (c2w): share of the points in the current view (ball around the current camera) that the
    historical camera also sees within `POINTS_RADIUS`."""
    seen = pts[_in_fov(pts, np.zeros(1), np.zeros(1), fov)]
    rel = np.linalg.inv(cur)[None] @ hist                       # hist cameras in the current frame
    pos, fwd = rel[:, :3, 3], rel[:, :3, 2]
    yaw = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2]))
    pitch = np.degrees(np.arctan2(fwd[:, 1], np.hypot(fwd[:, 0], fwd[:, 2])))
    vec = seen[None] - pos[:, None]                             # [n, P, 3]
    ok = _in_fov(vec, yaw[:, None], pitch[:, None], fov) & (np.linalg.norm(vec, axis=-1) < POINTS_RADIUS)
    return ok.mean(1) if len(seen) else np.zeros(len(hist))


def overlap_matrix(poses: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """O[c, j] = overlap of chunk j's view with chunk c's (normalized by c's view)."""
    return np.stack([fov_overlap(p, poses, pts) for p in poses])


def retrieval_check(traces: pd.DataFrame, pts: np.ndarray) -> pd.DataFrame:
    """Re-run upstream's retrieval choice (`select_aligned_memory_frames`: the older chunk h whose
    latents h*4 and h*4+2 overlap the current chunk's 4 latents most, 60 x 35 deg FOV) on this
    script's HY-World poses, and compare with the chunk each run actually retrieved."""
    rows = []
    if "ctx_chunks" not in traces:
        return pd.DataFrame()
    hy = traces[(traces.model == "hyworld") & traces.ctx_chunks.notna()]
    for wl_name, t in hy.groupby("workload"):
        lat = hy_latent_poses(Workload.load(workload_path(wl_name)).chunk_actions)
        for c, ctx in zip(t.chunk_idx, t.ctx_chunks):
            if c < STEADY["hyworld"]:
                continue
            actual = [i for i in ctx if i != 0 and not c - 3 <= i < c]
            cands = np.arange(1, c - 3)
            hist = lat[np.concatenate([cands * 4, cands * 4 + 2])]
            d = np.mean([1 - fov_overlap(lat[q], hist, pts, HY_RETRIEVAL_FOV).reshape(2, -1).mean(0)
                         for q in range(4 * c, 4 * c + 4)], axis=0)
            best = cands[np.argmin(d)]
            got = actual[0] if actual else None
            rows.append({"workload": wl_name, "chunk": c, "retrieved": got, "predicted": int(best),
                         "match": got == best, "dist_retrieved": d[got - 1] if got else np.nan,
                         "dist_best": d.min()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ref runs (rq2_sweep)

def ref_evals(traces: pd.DataFrame, ref_runs: Path) -> dict:
    """{(model, workload): eval.json of the clean ref run with the same policy and seed}."""
    out = {}
    for (m, w, pol, seed), _ in traces.groupby(["model", "workload", "policy", "seed"]):
        f = ref_runs / m / w / pol / f"clean-seed{seed}" / "eval.json"
        if f.exists():
            out[(m, w)] = json.loads(f.read_text())
    return out


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)).rank(), pd.Series(np.asarray(b, float)).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan


def two_way(df: pd.DataFrame, cols: list[str], a: list[str], b: list[str], iters: int = 50) -> pd.DataFrame:
    """`cols` with additive fixed effects of groups `a` and `b` removed (alternating demeaning)."""
    x = df[cols].astype(float).copy()
    ga, gb = [df[k] for k in a], [df[k] for k in b]
    for _ in range(iters):
        x -= x.groupby(ga).transform("mean")
        x -= x.groupby(gb).transform("mean")
    return x


# ---------------------------------------------------------------- (1) mass vs age

def age_tables(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Steady-state rel by exact age (chunk 0 apart) and the role summary per model."""
    st = _steady(m)
    past = st[(st.role == "past") & (st.key != 0)]
    by_age = _scene_stats(past, ["model", "age"], "rel")
    chunks = st.groupby(["model", "workload", "chunk"])
    split = pd.DataFrame({
        "self": st[st.role == "self"].groupby(["model", "workload", "chunk"]).mass.sum(),
        "text": st[st.role == "text"].groupby(["model", "workload", "chunk"]).mass.sum(),
        "chunk0": st[(st.role == "past") & (st.key == 0)].groupby(["model", "workload", "chunk"]).mass.sum(),
        "chunk0_rel": st[(st.role == "past") & (st.key == 0)].groupby(["model", "workload", "chunk"]).rel.sum(),
        "previous": st[st.age == 1].groupby(["model", "workload", "chunk"]).mass.sum(),
        "previous_rel": st[st.age == 1].groupby(["model", "workload", "chunk"]).rel.sum(),
        "n_past": chunks.n_past.first()}).reset_index()
    split["text"] = split.text.fillna(0)
    split["other_past"] = 1 - split[["self", "text", "chunk0", "previous"]].sum(1)
    rows = []
    for model, g in split.groupby("model"):
        s = g.groupby("workload").mean(numeric_only=True).mean()
        bins = past[past.model == model].assign(b=pd.cut(past.age, AGE_BINS, right=False))
        rel_bins = bins.groupby(["b", "workload"], observed=True).rel.mean().groupby("b", observed=True).mean()
        rows.append({"model": model, "steady_from_chunk": STEADY[model], "chunks": len(g),
                     **{k: s[k] for k in ("n_past", "self", "text", "chunk0", "previous", "other_past",
                                          "chunk0_rel", "previous_rel")},
                     **{f"rel_age_{_bin_label(b)}": v for b, v in rel_bins.items()}})
    return by_age, pd.DataFrame(rows)


def _bin_label(b) -> str:
    return str(b.left) if b.right - b.left == 1 else f"{b.left}-{b.right - 1}"


def layer_age(m_layers: dict) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Per model: [layer, column] mean log2 rel (scene mean), columns chunk 0 then AGE_BINS."""
    cols = ["chunk 0"] + [_bin_label(pd.Interval(a, b, closed="left")) for a, b in zip(AGE_BINS, AGE_BINS[1:])]
    acc: dict = {}
    for (model, wl, c), (keys, arr) in m_layers.items():
        if c < STEADY[model]:
            continue
        past = [i for i, k in enumerate(keys) if 0 <= k < c]
        if not past:
            continue
        p = arr[past]
        rel = p / (p.sum(0, keepdims=True) / len(past))
        for i, row in zip(past, rel):
            k = keys[i]
            col = 0 if k == 0 else 1 + int(np.searchsorted(AGE_BINS, c - k, side="right") - 1)
            acc.setdefault((model, wl, col), []).append(np.log2(row))
    out = {}
    for model in [x for x in MODELS if any(k[0] == x for k in m_layers)]:
        n_layers = next(a.shape[1] for (mm, _, _), (_, a) in m_layers.items() if mm == model)
        grid = np.full((n_layers, len(cols)), np.nan)
        for col in range(len(cols)):
            per_scene = [np.mean(v, 0) for (mm, _, cc), v in acc.items() if mm == model and cc == col]
            if per_scene:
                grid[:, col] = np.mean(per_scene, 0)
        out[model] = (grid, cols)
    return out


# ---------------------------------------------------------------- (2) concentration

def _sink_recent_order(keys: np.ndarray) -> np.ndarray:
    """sink_window's keep order: chunk 0 first, then newest to oldest."""
    return np.array(sorted(range(len(keys)), key=lambda i: (keys[i] != 0, -keys[i])))


def _k_for(cov: np.ndarray, q: float) -> int:
    return int(np.searchsorted(cov, q - 1e-9) + 1)


def concentration(m_layers: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per steady chunk: coverage curves of the past-chunk mass (layer mean) for oracle top-k and
    sink + recent, and per-layer oracle k90. Returns (per chunk, coverage by k, per layer)."""
    chunk_rows, cov_rows, layer_rows = [], [], []
    for (model, wl, c), (keys, arr) in m_layers.items():
        if c < STEADY[model]:
            continue
        past = [i for i, k in enumerate(keys) if 0 <= k < c]
        ks, p = np.array([keys[i] for i in past]), arr[past]
        w = p.mean(1) / p.mean(1).sum()
        oracle, window = np.cumsum(np.sort(w)[::-1]), np.cumsum(w[_sink_recent_order(ks)])
        recent = np.cumsum(w[np.argsort(-ks)])
        r = {"model": model, "workload": wl, "chunk": c, "n_past": len(ks)}
        for q in (0.5, 0.8, 0.9, 0.95):
            r[f"k{int(q * 100)}_oracle"] = _k_for(oracle, q)
            r[f"k{int(q * 100)}_sink_recent"] = _k_for(window, q)
        r["k90_recent_only"] = _k_for(recent, 0.9)
        for k in (2, 4, 8, 16):
            r[f"cov{k}_oracle"] = oracle[min(k, len(ks)) - 1]
            r[f"cov{k}_sink_recent"] = window[min(k, len(ks)) - 1]
        pl = p / p.sum(0, keepdims=True)
        k90l = [_k_for(np.cumsum(np.sort(pl[:, l])[::-1]), 0.9) for l in range(p.shape[1])]
        r["k90_layer_median"], r["k90_layer_min"] = float(np.median(k90l)), int(min(k90l))
        chunk_rows.append(r)
        for k in range(1, len(ks) + 1):
            cov_rows.append((model, wl, c, k, len(ks), oracle[k - 1], window[k - 1], k / len(ks)))
        for l, kk in enumerate(k90l):
            sw = _k_for(np.cumsum(pl[_sink_recent_order(ks), l]), 0.9)
            layer_rows.append((model, wl, c, l, len(ks), kk, sw))
    cov = pd.DataFrame(cov_rows, columns=["model", "workload", "chunk", "k", "n_past", "oracle", "sink_recent",
                                          "uniform"])
    lay = pd.DataFrame(layer_rows, columns=["model", "workload", "chunk", "layer", "n_past", "k90_oracle",
                                            "k90_sink_recent"])
    return pd.DataFrame(chunk_rows), cov, lay


# ---------------------------------------------------------------- (3) view overlap

def overlap_table(m: pd.DataFrame, refs: dict, pts: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Past non-sink keys (c >= 2) with the FOV overlap of chunk j's end pose with chunk c's
    (`overlap`; LingBot also `overlap_cmd` from the canonical command)."""
    out, sources = [], {}
    past = m[(m.role == "past") & (m.key != 0) & (m.chunk >= 2)]
    for (model, wl_name), g in past.groupby(["model", "workload"]):
        if not workload_path(wl_name).exists():
            continue
        wl = Workload.load(workload_path(wl_name))
        poses, src = chunk_poses(model, wl, refs.get((model, wl_name), {}))
        sources.setdefault(model, set()).add(src)
        if poses is None:
            continue
        g = g.copy()
        g["overlap"] = overlap_matrix(poses, pts)[g.chunk, g.key]
        g["overlap_cmd"] = overlap_matrix(np.array(wl.poses).reshape(-1, 4, 4), pts)[g.chunk, g.key] \
            if model == "lingbot" else np.nan
        g["rotation_only"] = rotation_only(wl.chunk_actions)
        out.append(g)
    if not out:
        return pd.DataFrame(), sources
    ov = pd.concat(out, ignore_index=True)
    ov["log2_rel"] = np.log2(ov.rel)
    ov["dev"] = ov.log2_rel - ov.groupby(["model", "workload", "age"]).log2_rel.transform("mean")
    return ov, sources


OVERLAP_BINS = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001]


def overlap_stats(ov: pd.DataFrame) -> pd.DataFrame:
    """Per model (and pose source): within-(scene, age) Spearman of overlap vs mass; the
    two-way fixed-effect correlation and slope (scene x age and scene x query chunk removed,
    so neither age nor the phase of the path drives it); mean dev per overlap bin."""
    rows = []
    for model, g in ov.groupby("model"):
        for col, src in (("overlap", "primary"), ("overlap_cmd", "commanded")):
            if g[col].isna().all():
                continue
            rho = [(spearman(h[col], h.log2_rel), len(h)) for _, h in g.groupby(["workload", "age"])
                   if len(h) >= 5 and h[col].std() > 0.02]
            rho = [(r, n) for r, n in rho if r == r]
            tw = two_way(g, ["log2_rel", col], ["workload", "age"], ["workload", "chunk"])
            r = {"model": model, "poses": src, "workloads": g.workload.nunique(), "keys": len(g),
                 "rho_within_age": np.average([r for r, _ in rho], weights=[n for _, n in rho]) if rho else np.nan,
                 "age_groups": len(rho), "r_two_way": float(np.corrcoef(tw.log2_rel, tw[col])[0, 1]),
                 "slope_log2_per_overlap": float(np.polyfit(tw[col], tw.log2_rel, 1)[0])}
            dev = g.dev if col == "overlap" else \
                g.log2_rel - g.groupby(["workload", "age"]).log2_rel.transform("mean")
            b = pd.cut(g[col], OVERLAP_BINS, right=False)
            for iv, (mean, n) in dev.groupby(b, observed=True).agg(["mean", "count"]).iterrows():
                r[f"dev_{iv.left:g}-{min(iv.right, 1):g}"] = mean
                r[f"n_{iv.left:g}-{min(iv.right, 1):g}"] = n
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (4) revisits

def revisit_table(m: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """One row per revisit pair (first view != chunk 0) of the ref runs: rel mass on the first
    view while generating the revisit (NaN if not in context), the mean rel mass of its same-gap
    phase-matched control pairs whose first chunk was in context, and LPIPS."""
    rel = m[m.role == "past"].set_index(["model", "workload", "chunk", "key"]).rel.to_dict()
    rows = []
    for (model, wl), ev in refs.items():
        offs = (ev.get("camera") or {}).get("pair_offset_deg", {})
        for key, lp in (ev.get("revisit_lpips") or {}).items():
            f, r = map(int, key.split("->"))
            if f == 0:
                continue
            ctl = (ev.get("revisit_control") or {}).get(key, {})
            cm = [rel.get((model, wl, int(k.split("->")[1]), int(k.split("->")[0]))) for k in ctl]
            cm = [x for x in cm if x is not None]
            rows.append({"model": model, "workload": wl, "first": f, "revisit": r, "gap": r - f,
                         "rel_first": rel.get((model, wl, r, f), np.nan),
                         "rel_control": np.mean(cm) if cm else np.nan, "n_control_in_ctx": len(cm),
                         "lpips": lp, "lpips_control": np.mean(list(ctl.values())) if ctl else np.nan,
                         "offset_deg": offs.get(key, np.nan)})
    p = pd.DataFrame(rows)
    p["log2_ratio"] = np.log2(p.rel_first / p.rel_control)
    p["lpips_diff"] = p.lpips - p.lpips_control
    return p


REV_GAPS = [2, 5, 9, 17, 33, 61]


def revisit_stats(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    v = p.dropna(subset=["log2_ratio"]).assign(gb=lambda d: pd.cut(d.gap, REV_GAPS, right=False))
    for model, g in v.groupby("model"):
        both = g.dropna(subset=["lpips_diff"])
        dm = both[["log2_ratio", "lpips_diff"]] - both.groupby(["workload", "gb"], observed=True)[
            ["log2_ratio", "lpips_diff"]].transform("mean")
        r = {"model": model, "pairs": len(p[p.model == model]), "pairs_compared": len(g),
             "log2_ratio": g.groupby("workload").log2_ratio.mean().mean(), "frac_above": (g.log2_ratio > 0).mean(),
             "rho_mass_vs_lpips_diff": spearman(both.log2_ratio, both.lpips_diff),
             "r_mass_vs_lpips_diff_within_scene_gap": float(np.corrcoef(dm.log2_ratio, dm.lpips_diff)[0, 1])}
        for b, h in g.groupby("gb", observed=True):
            r[f"log2_ratio_gap_{b.left}-{b.right - 1}"] = h.groupby("workload").log2_ratio.mean().mean()
            r[f"pairs_gap_{b.left}-{b.right - 1}"] = len(h)
        if g.offset_deg.notna().any():
            for name, sel in (("aligned", g.offset_deg < 10), ("not_aligned", g.offset_deg >= 10)):
                r[f"log2_ratio_{name}"], r[f"pairs_{name}"] = g[sel].log2_ratio.mean(), int(sel.sum())
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (5) HY-World roles

HY_ROLES = ["text", "chunk 0", "recent 1", "recent 2", "recent 3", "retrieved", "self"]


def hy_role(key: int, c: int) -> str:
    if key < 0:
        return "text"
    if key == c:
        return "self"
    if key == 0:
        return "chunk 0"
    return f"recent {c - key}" if c - key <= 3 else "retrieved"


def hy_roles(m: pd.DataFrame, m_layers: dict, pairs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Steady-state HY-World mass by role: per-chunk table (incl. whether the retrieved chunk is an
    earlier view of the place the chunk revisits), [layer, role] mean mass, and a summary."""
    hy = _steady(m[m.model == "hyworld"]).copy()
    hy["role_hy"] = [hy_role(k, c) for k, c in zip(hy.key, hy.chunk)]
    firsts = pairs[pairs.model == "hyworld"].groupby(["workload", "revisit"])["first"].agg(set).to_dict() \
        if len(pairs) else {}
    ret = hy[hy.role_hy == "retrieved"][["workload", "chunk", "key", "mass", "rel"]]
    ret["place"] = [k in firsts.get((w, c), set()) if (w, c) in firsts else np.nan
                    for w, c, k in zip(ret.workload, ret.chunk, ret.key)]
    grids = []
    for (model, wl, c), (keys, arr) in m_layers.items():
        if model == "hyworld" and c >= STEADY["hyworld"]:
            g = np.zeros((arr.shape[1], len(HY_ROLES)))
            for k, row in zip(keys, arr):
                g[:, HY_ROLES.index(hy_role(k, c))] += row
            grids.append(g)
    per_scene = hy.groupby(["workload", "chunk", "role_hy"]).mass.sum().groupby(["workload", "role_hy"]).mean()
    summ = per_scene.groupby("role_hy").agg(mean="mean", q25=lambda x: x.quantile(.25),
                                            q75=lambda x: x.quantile(.75)).reindex(HY_ROLES)
    summ["rel_mean"] = hy.groupby("role_hy").rel.mean().reindex(HY_ROLES)
    return ret, np.mean(grids, 0), summ.reset_index().rename(columns={"role_hy": "role"})


# ---------------------------------------------------------------- figures

def _age_axis(ax, max_age: int) -> None:
    ax.set_xscale("log", base=2)
    ticks = [t for t in (1, 2, 4, 8, 16, 32, 64) if t <= max_age]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("Age of the past chunk (chunks before the one generated)", fontsize=9, color=TEXT_2)


def _model_handles(models) -> tuple[list, list]:
    return [plt.Line2D([], [], color=MODEL_COLORS[x], **LINE) for x in models], [NAMES[x] for x in models]


def plot_mass_age(m: pd.DataFrame, by_age: pd.DataFrame, title: str, out: Path) -> Path:
    models = [x for x in MODELS if x in set(m.model)]
    fig, axes = style.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    style.panel_title(ax, "Past chunks by age (chunk 0 apart), steady state")
    for model in models:
        d = by_age[by_age.model == model]
        d = d[d.scenes >= min(MIN_SCENES, d.scenes.max())].sort_values("age")
        ax.fill_between(d.age, d.q25, d.q75, color=MODEL_COLORS[model], alpha=0.15, linewidth=0)
        ax.plot(d.age, d["mean"], color=MODEL_COLORS[model], **LINE)
    ax.axhline(1, color=TEXT_2, linewidth=1, zorder=1)
    ax.set_yscale("log", base=2)
    _age_axis(ax, by_age.age.max())
    ax.set_ylabel("Mass / uniform share of past-chunk mass", fontsize=9, color=TEXT_2)
    for ax, col, ttl, ylabel, log in (
            (axes[1], "rel", "Chunk 0 (age = chunk index)", "Mass / uniform share", True),
            (axes[2], "mass", "The chunk itself (self-attention to its own tokens)", "Share of all attention mass", False)):
        style.panel_title(ax, ttl)
        sel = m[(m.role == "past") & (m.key == 0)] if col == "rel" else m[m.role == "self"]
        sel = sel[sel.chunk >= 1]
        for model in models:
            d = _scene_stats(sel[sel.model == model], ["chunk"], col)
            ax.fill_between(d.chunk, d.q25, d.q75, color=MODEL_COLORS[model], alpha=0.15, linewidth=0)
            ax.plot(d.chunk, d["mean"], color=MODEL_COLORS[model], **LINE)
        if log:
            ax.axhline(1, color=TEXT_2, linewidth=1, zorder=1)
            ax.set_yscale("log", base=2)
        ax.set_xlabel("Chunk being generated", fontsize=9, color=TEXT_2)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT_2)
    return style.finish(fig, title, *_model_handles(models), out)


def plot_layer_age(grids: dict, title: str, out: Path) -> Path:
    fig, axes = style.subplots(1, len(grids), figsize=(5 * len(grids), 5.4), gridspec_kw={"wspace": 0.25},
                               squeeze=False)
    axes = axes[0]
    norm = TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2)
    for ax, model in zip(axes, grids):
        grid, cols = grids[model]
        keep = ~np.all(np.isnan(grid), 0)
        im = ax.imshow(np.clip(grid[:, keep], -2, 2), aspect="auto", cmap=DIVERGING, norm=norm,
                       interpolation="nearest", origin="lower")
        ax.set_xticks(range(int(keep.sum())))
        ax.set_xticklabels([c for c, k in zip(cols, keep) if k], fontsize=8, rotation=0)
        ax.grid(False)
        ax.set_xlabel("Chunk 0, then age bin (chunks)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("Layer", fontsize=9, color=TEXT_2)
        style.panel_title(ax, NAMES[model])
    cb = fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.01)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["1/4", "1/2", "uniform", "2x", "4x"])
    cb.ax.tick_params(labelsize=8, colors=TEXT_2)
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.93, "Mass on a past chunk over the uniform share of past-chunk mass, per layer "
             "(log scale, mean over steady-state chunks, then scenes)", fontsize=9, color=TEXT_2)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.85, bottom=0.11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=style.SURFACE)
    plt.close(fig)
    return out


def plot_concentration(cov: pd.DataFrame, lay: pd.DataFrame, title: str, out: Path) -> Path:
    models = [x for x in MODELS if x in set(cov.model)]
    fig, axes = style.subplots(2, len(models), figsize=(5 * len(models), 8.4), squeeze=False)
    for j, model in enumerate(models):
        ax = axes[0, j]
        c = cov[cov.model == model]
        n_med = int(c.groupby(["workload", "chunk"]).n_past.first().median())
        style.panel_title(ax, f"{NAMES[model]} · median {n_med} past chunks")
        for col, color, dash in (("oracle", MODEL_COLORS[model], False), ("sink_recent", TEXT_2, True),
                                 ("uniform", TEXT_2, None)):
            d = c.groupby(["k", "workload"])[col].mean().groupby("k").mean()
            d = d[d.index <= n_med]
            kw = {**LINE, "linestyle": (0, (4, 3))} if dash else \
                {"linewidth": 1.2, "linestyle": (0, (1, 2))} if dash is None else LINE
            ax.plot(d.index, d.values, color=color, **kw)
        ax.axhline(0.9, color=TEXT_2, linewidth=1, zorder=1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Past chunks kept (k)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("Share of past-chunk mass covered", fontsize=9, color=TEXT_2)
        ax = axes[1, j]
        l = lay[lay.model == model]
        style.panel_title(ax, f"{SHORT[model]} · chunks for 90% of the mass, per layer")
        for col, color, dash in (("k90_oracle", MODEL_COLORS[model], False), ("k90_sink_recent", TEXT_2, True)):
            frac = l[col] / l.n_past
            d = frac.groupby([l.layer, l.workload]).mean().groupby("layer").mean()
            ax.plot(d.index, d.values, color=color, **({**LINE, "linestyle": (0, (4, 3))} if dash else LINE))
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Layer", fontsize=9, color=TEXT_2)
        ax.set_ylabel("k90 / past chunks in context", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, **LINE),
               plt.Line2D([], [], color=TEXT_2, **{**LINE, "linestyle": (0, (4, 3))}),
               plt.Line2D([], [], color=TEXT_2, linewidth=1.2, linestyle=(0, (1, 2)))]
    labels = ["oracle top-k by mass (model color)", "chunk 0 + k-1 most recent (sink_window)", "uniform (k / n)"]
    return style.finish(fig, title, handles, labels, out)


def plot_overlap(ov: pd.DataFrame, stats: pd.DataFrame, sources: dict, title: str, out: Path) -> Path:
    fig, axes = style.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        g = ov[ov.model == model]
        s = stats[(stats.model == model) & (stats.poses == "primary")]
        src = next((x for x in sorted(sources.get(model, [])) if not x.startswith("none")), "none")
        if g.empty or s.empty:
            style.panel_title(ax, f"{SHORT[model]} · no poses")
            continue
        s = s.iloc[0]
        style.panel_title(ax, f"{SHORT[model]} · {src}\n{g.workload.nunique()} scenes, two-way r = "
                              f"{s.r_two_way:.2f}, slope {s.slope_log2_per_overlap:.2f} log2/overlap")
        for col, color, dash in (("overlap", MODEL_COLORS[model], False), ("overlap_cmd", TEXT_2, True)):
            if g[col].isna().all():
                continue
            dev = g.log2_rel - g.groupby(["workload", "age"]).log2_rel.transform("mean")
            b = pd.cut(g[col], OVERLAP_BINS, right=False)
            d = dev.groupby(b, observed=True).agg(["mean", "count"])
            d = d[d["count"] >= MIN_BIN_KEYS]
            x = [(iv.left + min(iv.right, 1)) / 2 for iv in d.index]
            ax.plot(x, d["mean"], color=color, marker="o", markersize=6, markeredgecolor=style.SURFACE,
                    **({**LINE, "linestyle": (0, (4, 3))} if dash else LINE))
        ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("FOV overlap of the past chunk's view with the current one", fontsize=9, color=TEXT_2)
    axes[0].set_ylabel("log2 mass vs same-age keys of the run", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=TEXT, marker="o", **LINE),
               plt.Line2D([], [], color=TEXT_2, marker="o", **{**LINE, "linestyle": (0, (4, 3))})]
    return style.finish(fig, title, handles, ["poses as named in each panel", "LingBot: commanded poses instead"],
                        out)


def plot_revisit(p: pd.DataFrame, title: str, out: Path) -> Path:
    v = p.dropna(subset=["log2_ratio"]).assign(gb=lambda d: pd.cut(d.gap, REV_GAPS, right=False))
    fig, axes = style.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    style.panel_title(ax, "Mass on the first view vs same-gap control pairs")
    for model in MODELS:
        g = v[v.model == model]
        if g.empty:
            continue
        d = g.groupby(["gb", "workload"], observed=True).log2_ratio.mean().groupby("gb", observed=True).mean()
        n = g.groupby("gb", observed=True).size()
        d = d[n >= 10]
        x = [np.sqrt(b.left * (b.right - 1)) for b in d.index]
        ax.plot(x, d.values, color=MODEL_COLORS[model], marker="o", markersize=7, markeredgecolor=style.SURFACE, **LINE)
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
    _age_axis(ax, 60)
    ax.set_xlabel("Revisit gap (chunks)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("log2 (first-view mass / control mass)", fontsize=9, color=TEXT_2)
    ax = axes[1]
    style.panel_title(ax, "Revisit - control LPIPS by mass ratio (quintiles per model)")
    for model in MODELS:
        g = v[(v.model == model)].dropna(subset=["lpips_diff"])
        if len(g) < 25:
            continue
        q = pd.qcut(g.log2_ratio, 5, duplicates="drop")
        d = g.groupby(q, observed=True)[["log2_ratio", "lpips_diff"]].mean()
        ax.plot(d.log2_ratio, d.lpips_diff, color=MODEL_COLORS[model], marker="o", markersize=7,
                markeredgecolor=style.SURFACE, **LINE)
    ax.axhline(0, color=TEXT_2, linewidth=1, zorder=1)
    ax.axvline(0, color=TEXT_2, linewidth=1, zorder=1)
    ax.set_xlabel("log2 (first-view mass / control mass)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Revisit - control LPIPS (< 0: closer)", fontsize=9, color=TEXT_2)
    present = [x for x in MODELS if x in set(v.model)]
    return style.finish(fig, title, *_model_handles(present), out)


def plot_hy_roles(summ: pd.DataFrame, grid: np.ndarray, effects: pd.DataFrame | None, title: str, out: Path) -> Path:
    fig, axes = style.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    ax = axes[0]
    style.panel_title(ax, "Mass by context role (denoise, steady state)")
    y = np.arange(len(summ))[::-1]
    ax.barh(y, summ["mean"], height=0.6, color=MODEL_COLORS["hyworld"])
    ax.errorbar(summ["mean"], y, xerr=[summ["mean"] - summ.q25, summ.q75 - summ["mean"]], fmt="none",
                ecolor=TEXT_2, elinewidth=1, capsize=3)
    for yy, v, hi in zip(y, summ["mean"], summ.q75):
        ax.text(hi + 0.008, yy, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(summ.role, fontsize=9, color=TEXT)
    ax.set_xlabel("Share of attention mass (mean; whiskers: scene IQR)", fontsize=9, color=TEXT_2)
    ax = axes[1]
    im = ax.imshow(grid, aspect="auto", cmap=SEQUENTIAL, origin="lower", interpolation="nearest", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(len(HY_ROLES)))
    ax.set_xticklabels([r.replace("recent ", "rec ") for r in HY_ROLES], fontsize=8)
    ax.set_ylabel("Layer", fontsize=9, color=TEXT_2)
    style.panel_title(ax, "Mass by role per layer")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=TEXT_2)
    cb.outline.set_visible(False)
    ax = axes[2]
    style.panel_title(ax, "Context ablation: effect of keeping the source (loops)")
    if effects is not None and len(effects):
        e = effects[(effects.family == "rq2_loop") & (effects.subset == "all pairs")]
        srcs = ["sink", "recent", "retrieved"]
        for i, (gap, color) in enumerate((("2-4", SERIES[1]), (">=16", SERIES[0]))):
            vals = [e[(e.gaps == gap) & (e.source == s)].effect.mean() for s in srcs]
            ax.barh(np.arange(3)[::-1] + (0.18 if i == 0 else -0.18), vals, height=0.34, color=color)
        ax.set_yticks(np.arange(3)[::-1])
        ax.set_yticklabels(["chunk 0", "3 recent chunks", "retrieved chunk"], fontsize=9, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_xlabel("Change in revisit - control LPIPS (< 0: closer)", fontsize=9, color=TEXT_2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SERIES[1], SERIES[0])]
    return style.finish(fig, title, handles, ["ablation: gaps 2-4", "ablation: gaps >= 16"], out)


# ---------------------------------------------------------------- entry point

def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def make(runs: Path, out: Path, phase: str = "denoise", ref_runs: str = "runs/rq2_sweep",
         ablation: str = "figures/rq2_hy_ablation/ablation_effects.csv", points: int = 20000) -> list[Path]:
    traces = load_traces(runs)
    if traces.empty or "extra" not in traces:
        return []
    traces = traces[traces["mode"] == "instrumented"]
    m, m_layers = mass_table(traces, phase)
    if m.empty:
        return []
    refs = ref_evals(traces, _abs(ref_runs))
    pts = sphere_points(points)
    gpu = traces.gpu.mode().iloc[0]
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def csv(df: pd.DataFrame, name: str) -> None:
        df.to_csv(out / name, index=False, float_format="%.4f")
        written.append(out / name)

    by_age, roles = age_tables(m)
    csv(roles, "mass_summary.csv")
    csv(by_age, "mass_age.csv")
    written.append(plot_mass_age(m, by_age, f"RQ3 · attention mass by chunk age on {gpu} ({phase}, 20 loops)",
                                 out / "mass_age.png"))
    written.append(plot_layer_age(layer_age(m_layers), f"RQ3 · mass by layer and chunk age on {gpu} ({phase})",
                                  out / "mass_layer_age.png"))

    per_chunk, cov, lay = concentration(m_layers)
    conc = per_chunk.drop(columns=["workload", "chunk"]).groupby("model").median().reset_index()
    conc.insert(1, "chunks", per_chunk.groupby("model").size().values)
    csv(conc, "concentration.csv")
    written.append(plot_concentration(cov, lay, f"RQ3 · how concentrated is the past-chunk mass? ({gpu}, {phase})",
                                      out / "concentration.png"))

    ov, sources = overlap_table(m, refs, pts)
    if len(ov):
        ostats = overlap_stats(ov)
        ostats.insert(2, "pose_source", [", ".join(sorted(sources.get(r.model, []))) if r.poses == "primary"
                                         else "commanded (canonical)" for r in ostats.itertuples()])
        csv(ostats, "mass_overlap.csv")
        written.append(plot_overlap(ov, ostats, sources, f"RQ3 · mass vs view overlap at fixed age ({gpu}, {phase})",
                                    out / "mass_overlap.png"))
    rc = retrieval_check(traces, pts)
    if len(rc):
        csv(rc, "retrieval_check.csv")

    pairs = revisit_table(m, refs) if refs else pd.DataFrame()
    if len(pairs):
        csv(revisit_stats(pairs), "revisit_mass.csv")
        csv(pairs, "revisit_pairs.csv")
        written.append(plot_revisit(pairs, f"RQ3 · do revisits draw mass back to the first view? ({gpu}, {phase})",
                                    out / "revisit_mass.png"))

    if (m.model == "hyworld").any():
        ret, grid, summ = hy_roles(m, m_layers, pairs)
        place = ret.dropna(subset=["place"]).groupby("place").rel.agg(["mean", "count"])
        for flag, name in ((True, "place"), (False, "not_place")):
            summ[f"retrieved_rel_{name}"] = np.where(summ.role == "retrieved", place["mean"].get(flag, np.nan), np.nan)
            summ[f"retrieved_chunks_{name}"] = np.where(summ.role == "retrieved", place["count"].get(flag, 0), np.nan)
        csv(summ, "hy_roles.csv")
        effects = pd.read_csv(_abs(ablation)) if _abs(ablation).exists() else None
        written.append(plot_hy_roles(summ, grid, effects, f"RQ3 · HY-World: attention mass by context role vs "
                                     f"what each role does ({gpu})", out / "hy_roles.png"))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/rq3"))
    ap.add_argument("--phase", default="denoise")
    ap.add_argument("--ref-runs", default="runs/rq2_sweep")
    args = ap.parse_args()
    for f in make(args.root, args.out, phase=args.phase, ref_runs=args.ref_runs):
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
