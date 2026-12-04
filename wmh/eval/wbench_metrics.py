"""WBench tier-1 metrics per chunk (RQ3 quality, plan A0). Runs in `wm-wbench` on a finished run directory.

Tier 1 = the metrics that need only small weights and pip installs (docs/results/rq3.md, "After stage 26"):
`background_consistency` (CLIP-B/32), `subject_consistency` (DINOv2-B + CLIP-B/16; no SAM2 masks, so whole frames),
`imaging_quality` (MUSIQ), `aesthetic_quality` (CLIP-L/14 + LAION head), `temporal_flickering`, `motion_smoothness`
(AMT-S), `dynamic_degree` (RAFT). The models, their preprocessing and the per-term formulas are WBench's own
(third_party/WBench @ 01cd5fc, metric classes in src/metrics/); nothing upstream is edited.

Per chunk, not per video: arms of one session share every frame up to their first eviction, so a whole-video score
dilutes the difference. Each metric is a mean of per-frame or per-pair/triple terms, so it is computed densely and the
terms are grouped by chunk:
- Terms keep WBench's time scale: a pair term compares frames `s` apart, `s = max(1, round(fps / f))` with `f` WBench's
  sampling rate for that metric (`SAMPLE_FPS`: 2 fps for the consistency / per-frame-quality metrics, 10 for flickering
  and motion smoothness, 8 for dynamic degree). WBench samples frames 0, s, 2s, ...; here every frame i >= s is an
  anchor, with the pair (i-s, i) or the triple (i-2s, i-s, i). Consistency terms are WBench's `max(0, cos)` of the
  anchor's features to the frame s before (`*_adj`) and to frame 0 of the session (`*_first`).
- A term belongs to the chunk of its latest frame (the anchor), so a chunk's value depends only on frames up to its end:
  two runs with the same frames up to chunk c have the same values up to c.
- Restricted to anchors at multiples of s (2s for motion smoothness), the terms are exactly WBench's whole-video
  formula on its sampled frames. Each run stores both WBench's own whole-video score (its code, its sampling: `video`)
  and the same score rebuilt from the per-chunk terms (`video_from_terms`); they agree to float error, a check that the
  dense terms are WBench's (dynamic degree is a thresholded count with an early stop, so it has no rebuilt value).

eval.json: `wbench = {"chunks": {metric: {"<c>": mean over the chunk's anchors}}, "video": {metric: WBench score},
"video_from_terms": {metric: score}, "meta": {...}}`. Per-chunk metrics: `background_consistency` (= (bg_clip_adj +
bg_clip_first) / 2), `bg_clip_adj`, `bg_clip_first` (CLIP-B/32 similarity to the session's first frame: scene drift),
`subject_consistency` (= (sc_dinov2_adj + sc_clip_first) / 2), `sc_dinov2_adj`, `sc_clip_first`, `imaging_quality`,
`aesthetic_quality`, `temporal_flickering`, `motion_smoothness`, `dynamic_degree` (fraction of pairs whose top-5% RAFT
flow exceeds WBench's threshold; WBench calls a video dynamic once that fraction reaches ~1/4), `flow_top5` (that flow,
px at 512 short side), `n_anchors`.

Cost knobs: `stride` scores only every stride-th anchor of the four heavy metrics (MUSIQ, CLIP-L, AMT, RAFT), `chunks`
only the chunks listed (frames they need from earlier chunks are decoded too).

Per-anchor terms: `score_run` also writes `wbench_terms.npz` next to eval.json (`<metric>__idx` anchor frames,
`<metric>__val` terms; `terms_to_chunks` regroups them), so other windows, a coarser stride or term-level comparisons
between runs need no rescoring (RQ3 (a) step A1).

The pure functions (steps, anchors, grouping) need numpy only; torch, WBench and its weights are imported in `score_run`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from wmh.config import DATA_ROOT, PROJECT_ROOT

WBENCH_ROOT = PROJECT_ROOT / "third_party" / "WBench"
WEIGHTS_DIR = DATA_ROOT / "checkpoints" / "wbench"
WEIGHTS_REVISION = "1c5fde9aed33c2659a620e244d0151b7741e237d"   # HF meituan-longcat/WBench-weights, tier-1 folders only

METRICS = ("background_consistency", "subject_consistency", "imaging_quality", "aesthetic_quality",
           "temporal_flickering", "motion_smoothness", "dynamic_degree")
# WBench's sampling rate per metric (fps): src/evaluate.py (background, 2 fps) and
# src/metrics/video_quality/evaluator.py FRAME_SAMPLING_CONFIG; subject consistency has no rate of its own in WBench
# (it uses SAM2's mask frames), the background rate is used.
SAMPLE_FPS = {"background_consistency": 2.0, "subject_consistency": 2.0, "imaging_quality": 2.0,
              "aesthetic_quality": 2.0, "temporal_flickering": 10.0, "motion_smoothness": 10.0, "dynamic_degree": 8.0}
HEAVY = ("imaging_quality", "aesthetic_quality", "motion_smoothness", "dynamic_degree")   # thinned by `stride`
# Frames each term reads, as multiples of the metric's step before the anchor.
SPAN = {"background_consistency": (1,), "subject_consistency": (1,), "imaging_quality": (), "aesthetic_quality": (),
        "temporal_flickering": (1,), "motion_smoothness": (1, 2), "dynamic_degree": (1,)}


# ---------------------------------------------------------------- pure plumbing (numpy only)

def frame_step(fps: float, sample_fps: float) -> int:
    """WBench's frame step for a sampling rate: `max(1, round(fps / sample_fps))` (Python rounding, as WBench)."""
    return max(1, round(fps / sample_fps))


def steps(fps: float) -> dict[str, int]:
    return {m: frame_step(fps, SAMPLE_FPS[m]) for m in METRICS}


def chunk_of(frames: np.ndarray | list[int], frames_total: list[int]) -> np.ndarray:
    """Chunk index of each frame; chunk c holds frames [frames_total[c-1], frames_total[c])."""
    return np.searchsorted(np.asarray(frames_total), np.asarray(frames), side="right")


def anchors(metric: str, n_frames: int, step: int, frames_total: list[int], chunks: set[int] | None = None,
            stride: int = 1) -> np.ndarray:
    """Anchor frames of `metric`: every frame whose term is defined (i >= step * the term's longest reach back; i >= 0
    for per-frame metrics), in the selected chunks, thinned to multiples of `stride` for the heavy metrics."""
    first = step * max(SPAN[metric], default=0)
    idx = np.arange(first, n_frames)
    if chunks is not None:
        idx = idx[np.isin(chunk_of(idx, frames_total), sorted(chunks))]
    if stride > 1 and metric in HEAVY:
        idx = idx[idx % stride == 0]
    return idx


def needed_frames(plan: dict[str, np.ndarray], step: dict[str, int], n_frames: int, whole_video: bool) -> set[int]:
    """Frames to decode: anchors, the frames their terms reach back to, frame 0 (`*_first`), and with `whole_video`
    WBench's own sampled frames."""
    need = {0}
    for m, idx in plan.items():
        need.update(idx.tolist())
        for k in SPAN[m]:
            need.update((idx - k * step[m]).tolist())
    if whole_video:
        for m in METRICS:
            need.update(range(0, n_frames, step[m]))
    return need


def group_by_chunk(idx: np.ndarray, values: np.ndarray, frames_total: list[int]) -> dict[str, float]:
    """{"<c>": mean of the values whose anchor frame is in chunk c}."""
    out = {}
    ch = chunk_of(idx, frames_total)
    for c in np.unique(ch):
        out[str(int(c))] = float(np.mean(np.asarray(values, dtype=np.float64)[ch == c]))
    return out


def cos_terms(feats: np.ndarray, rows: dict[int, int], idx: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """WBench's consistency terms at anchors `idx` from L2-normalised features (`rows`: frame -> feature row):
    `adj` = max(0, cos(f[i - step], f[i])), `first` = max(0, cos(f[0], f[i]))."""
    f = np.asarray(feats, dtype=np.float64)
    cur = f[[rows[i] for i in idx]]
    prev = f[[rows[i - step] for i in idx]]
    adj = np.maximum(0.0, np.sum(prev * cur, axis=1))
    first = np.maximum(0.0, cur @ f[rows[0]])
    return adj, first


def from_terms(idx: np.ndarray, values: np.ndarray, period: int, n_frames: int, start: int | None = None) -> float | None:
    """WBench's whole-video mean rebuilt from the terms at anchors `start, start + period, ...` (`start` defaults to
    `period`: pair / triple terms; per-frame terms start at 0), or None if any of them is missing."""
    want = np.arange(period if start is None else start, n_frames, period)
    pos = {int(i): k for k, i in enumerate(idx)}
    if not all(int(i) in pos for i in want):
        return None
    return float(np.mean([values[pos[int(i)]] for i in want])) if len(want) else None


def read_frames_total(run_dir: Path) -> list[int]:
    """Cumulative frame count after each chunk, from the run's trace."""
    with open(Path(run_dir) / "trace.jsonl") as f:
        return [json.loads(line)["frames_total"] for line in f if line.strip()]


# ---------------------------------------------------------------- WBench models (torch, lazily)

_SCORER = None   # one model set per process (evaluate.py --jobs scores many runs per process)


def _import_wbench() -> None:
    os.environ.setdefault("WBENCH_WEIGHTS_DIR", str(WEIGHTS_DIR))   # read by WBench's weight_utils at import
    if str(WBENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(WBENCH_ROOT))                        # WBench's package is the top-level `src`


class _Models:
    """WBench's metric classes, loaded once, in WBench's own order (RAFT before AMT: AMT's loader purges the bare
    `utils` modules both repos import)."""

    def __init__(self, device: str):
        import torch

        import typing

        _import_wbench()
        # WBench pins torch 2.4; from 2.6 torch.load defaults to weights_only=True, and AMT-S's checkpoint pickles a
        # typing.OrderedDict (the only non-default global in the tier-1 weights). Allow just that, keep weights_only.
        torch.serialization.add_safe_globals([typing.OrderedDict])
        torch.backends.cudnn.benchmark = False      # same kernels every call: per-chunk values must be reproducible
        torch.backends.cudnn.deterministic = True
        from src.metrics.consistency.background_consistency import BackgroundConsistencyMetric
        from src.metrics.consistency.subject_consistency import SubjectConsistencyMetric
        from src.metrics.video_quality import (get_aesthetic_quality_metric, get_dynamic_degree_metric,
                                               get_imaging_quality_metric, get_motion_smoothness_metric,
                                               get_temporal_flickering_metric)

        self.device = device
        self.aesthetic = get_aesthetic_quality_metric()(device=device)
        self.imaging = get_imaging_quality_metric()(device=device)
        self.flicker = get_temporal_flickering_metric()(device=device)
        self.dynamic = get_dynamic_degree_metric()(device=device)
        if self.dynamic.raft_model is None:
            # WBench falls back to Farneback flow without saying so; that would be a different metric.
            raise RuntimeError("RAFT did not load (third_party/WBench/third_party/RAFT initialised? raft/raft-things.pth?)")
        self.motion = get_motion_smoothness_metric()(device=device)
        self.background = BackgroundConsistencyMetric(device=device)
        self.subject = SubjectConsistencyMetric(device=device)
        self.subject._load_dinov2()
        self.subject._load_clip()

    # Per-term calls into WBench's code: one frame / pair / triple per call, so each term can be put in its chunk.
    def per_frame(self, metric, frames) -> np.ndarray:
        name = metric.name
        return np.array([metric.compute([f])[f"{name}_score"] for f in frames])

    def flicker_pairs(self, pairs) -> np.ndarray:
        return np.array([self.flicker.compute([a, b])["temporal_flickering_score"] for a, b in pairs])

    def motion_triples(self, triples) -> np.ndarray:
        return np.array([self.motion.compute([a, b, c])["motion_smoothness_score"] for a, b, c in triples])

    def flow_pairs(self, pairs) -> tuple[np.ndarray, float]:
        """Top-5% RAFT flow magnitude per pair and WBench's threshold, as in DynamicDegreeMetric._compute_raft."""
        import torch

        dd, mags, thres = self.dynamic, [], None
        with torch.no_grad():
            for a, b in pairs:
                ts = [torch.from_numpy(np.array(dd._resize_frame(f, 512)).astype(np.uint8)).permute(2, 0, 1).float()[None]
                      .to(self.device) for f in (a, b)]
                if thres is None:
                    thres = 6.0 * (min(ts[0].shape[-2:]) / 256.0)
                img1, img2 = dd.InputPadder(ts[0].shape).pad(ts[0], ts[1])
                _, flow_up = dd.raft_model(img1, img2, iters=20, test_mode=True)
                mags.append(dd._get_score_raft(flow_up))
        return np.array(mags), thres

    def features(self, frames) -> dict[str, np.ndarray]:
        """L2-normalised CLIP-B/32 (background), DINOv2-B and CLIP-B/16 (subject) features, WBench's extractors."""
        return {"bg_clip": self.background._extract_all_features(frames).cpu().numpy(),
                "sc_dinov2": self.subject._extract_dinov2_features(frames).cpu().numpy(),
                "sc_clip": self.subject._extract_clip_features(frames).cpu().numpy()}

    def whole_video(self, frames: dict[int, object], n_frames: int, step: dict[str, int]) -> dict[str, float]:
        """WBench's own scores on its own sampled frames (0, s, 2s, ...). Subject consistency without SAM2 masks."""
        out = {}
        sampled = lambda m: [frames[i] for i in range(0, n_frames, step[m])]
        out["background_consistency"] = self.background.compute(sampled("background_consistency"))["background_consistency_score"]
        out["subject_consistency"] = self.subject.compute(sampled("subject_consistency"))["subject_consistency_score"]
        for m in ("aesthetic_quality", "imaging_quality", "temporal_flickering", "dynamic_degree", "motion_smoothness"):
            out[m] = getattr(self, {"aesthetic_quality": "aesthetic", "imaging_quality": "imaging",
                                    "temporal_flickering": "flicker", "dynamic_degree": "dynamic",
                                    "motion_smoothness": "motion"}[m]).compute(sampled(m))[f"{m}_score"]
        return {k: float(v) for k, v in out.items()}


def _models(device: str) -> _Models:
    global _SCORER
    if _SCORER is None or _SCORER.device != device:
        _SCORER = _Models(device)
    return _SCORER


def decode(video: Path, keep: set[int] | None = None) -> tuple[dict[int, object], int, float]:
    """Decode with OpenCV as WBench does (BGR -> RGB PIL); returns ({frame: image} for `keep` (all if None), n, fps)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, i = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if keep is None or i in keep:
            frames[i] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return frames, i, fps


# ---------------------------------------------------------------- scoring

def score_frames(frames: dict[int, object], n_frames: int, fps: float, frames_total: list[int], models,
                 chunks: set[int] | None = None, stride: int = 1, whole_video: bool = True) -> dict:
    """Per-chunk WBench terms for one session's frames (see the module docstring for the output)."""
    step = steps(fps)
    plan = {m: anchors(m, n_frames, step[m], frames_total, chunks, stride) for m in METRICS}
    timing, out, rebuilt, terms = {}, {}, {}, {}

    def put(name, idx, vals, period=None, start=None):
        terms[name] = (np.asarray(idx, dtype=np.int64), np.asarray(vals, dtype=np.float64))
        out[name] = group_by_chunk(idx, vals, frames_total)
        if period is not None:
            rebuilt[name] = from_terms(idx, vals, period, n_frames, start)

    t = time.perf_counter()
    cons = sorted({0} | {int(j) for m in ("background_consistency", "subject_consistency")
                         for i in plan[m] for j in (i, i - step[m])})
    feats = models.features([frames[i] for i in cons])
    rows = {f: r for r, f in enumerate(cons)}
    for metric, prefix, fa, ff in (("background_consistency", "bg", "bg_clip", "bg_clip"),
                                   ("subject_consistency", "sc", "sc_dinov2", "sc_clip")):
        idx, s = plan[metric], step[metric]
        adj, _ = cos_terms(feats[fa], rows, idx, s)
        _, first = cos_terms(feats[ff], rows, idx, s)
        names = {"bg": ("bg_clip_adj", "bg_clip_first"), "sc": ("sc_dinov2_adj", "sc_clip_first")}[prefix]
        put(names[0], idx, adj)
        put(names[1], idx, first)
        put(metric, idx, (adj + first) / 2, s)
    ch = chunk_of(plan["background_consistency"], frames_total)
    out["n_anchors"] = {str(int(c)): int(np.sum(ch == c)) for c in np.unique(ch)}
    timing["consistency"] = time.perf_counter() - t

    for metric, attr in (("imaging_quality", "imaging"), ("aesthetic_quality", "aesthetic")):
        t = time.perf_counter()
        idx = plan[metric]
        put(metric, idx, models.per_frame(getattr(models, attr), [frames[i] for i in idx]), step[metric], 0)
        timing[metric] = time.perf_counter() - t

    t = time.perf_counter()
    idx, s = plan["temporal_flickering"], step["temporal_flickering"]
    put("temporal_flickering", idx, models.flicker_pairs([(frames[i - s], frames[i]) for i in idx]), s)
    timing["temporal_flickering"] = time.perf_counter() - t

    t = time.perf_counter()
    idx, s = plan["motion_smoothness"], step["motion_smoothness"]
    put("motion_smoothness", idx, models.motion_triples([(frames[i - 2 * s], frames[i - s], frames[i]) for i in idx]),
        2 * s)
    timing["motion_smoothness"] = time.perf_counter() - t

    t = time.perf_counter()
    idx, s = plan["dynamic_degree"], step["dynamic_degree"]
    mags, thres = models.flow_pairs([(frames[i - s], frames[i]) for i in idx])
    put("flow_top5", idx, mags)
    put("dynamic_degree", idx, (mags > thres).astype(float) if len(mags) else mags)
    timing["dynamic_degree"] = time.perf_counter() - t

    result = {"chunks": out, "video_from_terms": rebuilt, "terms": terms,
              "meta": {"fps": fps, "n_frames": n_frames, "steps": step, "stride": stride,
                       "chunks": None if chunks is None else sorted(chunks), "flow_threshold": thres,
                       "subject_masks": False, "time_s": timing}}
    if whole_video:
        t = time.perf_counter()
        result["video"] = models.whole_video(frames, n_frames, step)
        timing["whole_video"] = time.perf_counter() - t
    return result


def score_run(run_dir: Path, chunks: set[int] | None = None, stride: int = 1, whole_video: bool = True,
              device: str | None = None, save_terms: bool = True) -> dict:
    """Score `run_dir/video.mp4` per chunk (chunk boundaries from trace.jsonl's frames_total); with `save_terms` the
    per-anchor terms go to `run_dir/wbench_terms.npz` (not into the returned dict, which is what eval.json stores)."""
    import torch

    run_dir = Path(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    frames_total = read_frames_total(run_dir)
    t0 = time.perf_counter()
    models = _models(device)
    t_load = time.perf_counter() - t0

    # The frame count and fps come from the container; the trace must account for every frame.
    import cv2
    cap = cv2.VideoCapture(str(run_dir / "video.mp4"))
    n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    step = steps(fps)
    plan = {m: anchors(m, n_frames, step[m], frames_total, chunks, stride) for m in METRICS}
    t0 = time.perf_counter()
    frames, n_decoded, _ = decode(run_dir / "video.mp4", needed_frames(plan, step, n_frames, whole_video))
    t_decode = time.perf_counter() - t0
    if n_decoded != frames_total[-1] or n_decoded != n_frames:
        raise ValueError(f"{run_dir}: video has {n_decoded} frames (header {n_frames}), trace {frames_total[-1]}")

    result = score_frames(frames, n_frames, fps, frames_total, models, chunks, stride, whole_video)
    result["meta"]["time_s"].update(load_models=t_load, decode=t_decode)
    terms = result.pop("terms")
    if save_terms:
        save_terms_npz(run_dir / TERMS_FILE, terms)
        result["meta"]["terms_file"] = TERMS_FILE
    result["meta"].update(device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                          torch=torch.__version__, weights=WEIGHTS_REVISION, wbench=_wbench_commit())
    return result


TERMS_FILE = "wbench_terms.npz"


def save_terms_npz(path: Path, terms: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    np.savez(path, **{f"{m}__{k}": a for m, (idx, val) in terms.items() for k, a in (("idx", idx), ("val", val))})


def load_terms(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{metric: (anchor frames, terms)} from a `wbench_terms.npz` (or a run directory holding one)."""
    path = Path(path)
    if path.is_dir():
        path = path / TERMS_FILE
    with np.load(path) as z:
        names = sorted({k.rsplit("__", 1)[0] for k in z.files})
        return {m: (z[f"{m}__idx"], z[f"{m}__val"]) for m in names}


def terms_to_chunks(terms: dict[str, tuple[np.ndarray, np.ndarray]], frames_total: list[int],
                    chunks: set[int] | None = None, stride: int = 1) -> dict[str, dict[str, float]]:
    """Per-chunk means from saved terms, as `score_run` with these `chunks` / `stride` would give them (`stride`
    thins the heavy metrics and their derived terms to anchors at multiples of `stride`)."""
    heavy = set(HEAVY) | {"flow_top5"}
    out = {}
    for m, (idx, val) in terms.items():
        keep = np.ones(len(idx), dtype=bool)
        if chunks is not None:
            keep &= np.isin(chunk_of(idx, frames_total), sorted(chunks))
        if stride > 1 and m in heavy:
            keep &= idx % stride == 0
        out[m] = group_by_chunk(idx[keep], val[keep], frames_total)
        if m == "background_consistency":
            ch = chunk_of(idx[keep], frames_total)
            out["n_anchors"] = {str(int(c)): int(np.sum(ch == c)) for c in np.unique(ch)}
    return out


def _wbench_commit() -> str | None:
    import subprocess

    r = subprocess.run(["git", "-C", str(WBENCH_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None
