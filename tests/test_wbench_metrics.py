"""WBench per-chunk scorer (wmh/eval/wbench_metrics.py): plumbing with numpy stand-ins for the models (no torch, no
GPU), and one check with WBench's real models on a tiny synthetic run (GPU, or CPU with WBENCH_CPU_TEST=1: ~7 min;
skipped without the wm-wbench deps/weights)."""

import importlib.util
import json
import os

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT
from wmh.eval import wbench_metrics as wb

FT = [9, 21, 33, 45]          # LingBot-like: chunk 0 has 9 frames, then 12 per chunk


def test_steps_match_wbench_sampling():
    assert wb.steps(16) == {"background_consistency": 8, "subject_consistency": 8, "imaging_quality": 8,
                            "aesthetic_quality": 8, "temporal_flickering": 2, "motion_smoothness": 2,
                            "dynamic_degree": 2}
    # Matrix-Game, 12 fps: Python's round(1.5) = 2, as in WBench.
    assert wb.steps(12)["temporal_flickering"] == 1 and wb.steps(12)["dynamic_degree"] == 2
    assert wb.steps(12)["background_consistency"] == 6


def test_chunk_of_and_anchors():
    assert wb.chunk_of([0, 8, 9, 20, 21, 44], FT).tolist() == [0, 0, 1, 1, 2, 3]
    a = wb.anchors("background_consistency", 45, 8, FT)
    assert a[0] == 8 and a[-1] == 44 and len(a) == 37
    assert wb.anchors("motion_smoothness", 45, 2, FT)[0] == 4               # triple (i-4, i-2, i)
    assert wb.anchors("imaging_quality", 45, 8, FT)[0] == 0                 # per-frame: from frame 0
    assert wb.anchors("background_consistency", 45, 8, FT, chunks={2}).tolist() == list(range(21, 33))
    # stride thins only the heavy metrics
    assert wb.anchors("imaging_quality", 45, 8, FT, stride=4).tolist() == list(range(0, 45, 4))
    assert len(wb.anchors("background_consistency", 45, 8, FT, stride=4)) == 37


def test_needed_frames_reach_back_into_earlier_chunks():
    step = wb.steps(16)
    plan = {m: wb.anchors(m, 45, step[m], FT, chunks={3}) for m in wb.METRICS}
    need = wb.needed_frames(plan, step, 45, whole_video=False)
    assert 0 in need and min(need - {0}) == 33 - 8 and max(need) == 44   # background pair (25, 33)
    assert wb.needed_frames(plan, step, 45, whole_video=True) >= set(range(0, 45, 2))


class FakeModels:
    """Numpy stand-ins with WBench's per-term formulas; frames are uint8 arrays."""

    def __init__(self):
        self.imaging = self.aesthetic = None

    def features(self, frames):
        f = lambda fr, k: (lambda v: v / np.linalg.norm(v))(np.asarray(fr, float).reshape(-1)[k::3][:16] + 1)
        return {"bg_clip": np.stack([f(x, 0) for x in frames]), "sc_dinov2": np.stack([f(x, 1) for x in frames]),
                "sc_clip": np.stack([f(x, 2) for x in frames])}

    def per_frame(self, metric, frames):
        return np.array([float(np.mean(x)) / 255 for x in frames])

    def flicker_pairs(self, pairs):
        return np.array([(255 - np.mean(np.abs(a.astype(float) - b))) / 255 for a, b in pairs])

    def motion_triples(self, triples):
        return np.array([(255 - np.mean(np.abs((a.astype(float) + c) / 2 - b))) / 255 for a, b, c in triples])

    def flow_pairs(self, pairs):
        return np.array([float(np.mean(np.abs(a.astype(float) - b))) for a, b in pairs]), 60.0

    def whole_video(self, frames, n, step):
        """WBench's whole-video formulas on its sampled frames 0, s, 2s, ... (BackgroundConsistencyMetric.compute etc.)"""
        out = {}
        for m, ka, kf in (("background_consistency", "bg_clip", "bg_clip"),
                          ("subject_consistency", "sc_dinov2", "sc_clip")):
            fr = [frames[i] for i in range(0, n, step[m])]
            fa, ff = self.features(fr)[ka], self.features(fr)[kf]
            out[m] = float(np.mean([(max(0, fa[i - 1] @ fa[i]) + max(0, ff[0] @ ff[i])) / 2 for i in range(1, len(fr))]))
        for m in ("imaging_quality", "aesthetic_quality"):
            out[m] = float(np.mean(self.per_frame(None, [frames[i] for i in range(0, n, step[m])])))
        fr = [frames[i] for i in range(0, n, step["temporal_flickering"])]
        out["temporal_flickering"] = float(np.mean(self.flicker_pairs(list(zip(fr[:-1], fr[1:])))))
        fr = [frames[i] for i in range(0, n, step["motion_smoothness"])]
        out["motion_smoothness"] = float(np.mean(self.motion_triples(
            [(fr[j], fr[j + 1], fr[j + 2]) for j in range(0, len(fr) - 2, 2)])))
        out["dynamic_degree"] = 0.0
        return out


def _video(n, seed, same_until=None, base_seed=0):
    rng, base = np.random.default_rng(seed), np.random.default_rng(base_seed)
    frames = {}
    for i in range(n):
        b = base.integers(0, 256, (6, 8, 3), dtype=np.uint8)
        frames[i] = b if same_until is not None and i < same_until else rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return frames


def test_per_chunk_values_depend_only_on_frames_up_to_the_chunk():
    m = FakeModels()
    a = wb.score_frames(_video(45, 1, same_until=21), 45, 16.0, FT, m)
    b = wb.score_frames(_video(45, 2, same_until=21), 45, 16.0, FT, m)   # same frames 0-20 (chunks 0-1)
    for metric, per in a["chunks"].items():
        for c in ("0", "1"):
            if c in per:
                assert per[c] == b["chunks"][metric][c], (metric, c)
        assert per["3"] != b["chunks"][metric]["3"] or metric in ("n_anchors", "dynamic_degree"), metric
    assert set(a["chunks"]["bg_clip_first"]) == {"0", "1", "2", "3"}
    assert a["chunks"]["n_anchors"] == {"0": 1, "1": 12, "2": 12, "3": 12}
    c = a["chunks"]
    assert c["background_consistency"]["2"] == pytest.approx((c["bg_clip_adj"]["2"] + c["bg_clip_first"]["2"]) / 2)


def test_terms_rebuild_wbench_whole_video_score():
    for fps, ft in ((16.0, FT), (12.0, [12, 24, 36, 48])):
        n = ft[-1]
        r = wb.score_frames(_video(n, 3), n, fps, ft, FakeModels())
        for metric, v in r["video_from_terms"].items():
            if metric in r["video"]:
                assert v == pytest.approx(r["video"][metric], abs=1e-12), (fps, metric)
        assert set(r["video_from_terms"]) >= {"background_consistency", "subject_consistency", "imaging_quality",
                                              "aesthetic_quality", "temporal_flickering", "motion_smoothness"}


def test_chunk_subset_and_stride():
    r = wb.score_frames(_video(45, 4), 45, 16.0, FT, FakeModels(), chunks={2, 3}, stride=2, whole_video=False)
    assert all(set(per) <= {"2", "3"} for per in r["chunks"].values())
    assert "video" not in r and r["meta"]["chunks"] == [2, 3] and r["meta"]["stride"] == 2
    full = wb.score_frames(_video(45, 4), 45, 16.0, FT, FakeModels(), whole_video=False)
    assert r["chunks"]["bg_clip_first"] == {k: full["chunks"]["bg_clip_first"][k] for k in ("2", "3")}


def test_saved_terms_regroup_to_any_window_and_stride(tmp_path):
    full = wb.score_frames(_video(45, 4), 45, 16.0, FT, FakeModels(), whole_video=False)
    wb.save_terms_npz(tmp_path / wb.TERMS_FILE, full["terms"])
    terms = wb.load_terms(tmp_path)
    assert wb.terms_to_chunks(terms, FT) == full["chunks"]
    for chunks, stride in (({2, 3}, 2), (None, 2), ({1}, 3)):
        r = wb.score_frames(_video(45, 4), 45, 16.0, FT, FakeModels(), chunks=chunks, stride=stride, whole_video=False)
        assert wb.terms_to_chunks(terms, FT, chunks, stride) == r["chunks"], (chunks, stride)


# ---------------------------------------------------------------- evaluate.py / analysis wiring

spec = importlib.util.spec_from_file_location("evaluate", PROJECT_ROOT / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def _run(tmp_path):
    run = tmp_path / "exp" / "lingbot" / "w" / "full" / "clean-seed0"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("experiment: exp\nworkload: {name: w}\nmodel: {name: lingbot}\n"
                                     "policy: {name: full}\nmode: clean\nseed: 0\n")
    (run / "DONE").touch()
    return run


def test_evaluate_writes_wbench_and_passes_options(tmp_path, monkeypatch):
    run = _run(tmp_path)

    class W:
        revisit_pairs, meta, chunk_actions, poses = [], {}, [], None
    monkeypatch.setattr(ev, "workload_path", lambda name: name)
    monkeypatch.setattr(ev.Workload, "load", staticmethod(lambda p: W))
    calls = []
    monkeypatch.setattr(wb, "score_run", lambda r, **kw: calls.append(kw) or {"chunks": {"bg_clip_first": {"38": 0.9}}})
    opts = {"chunks": ev.parse_chunks("38-60"), "stride": 2}
    assert ev.score_and_write(run, ["wbench"], force=False, wbench=opts) is True
    assert calls == [{"chunks": set(range(38, 61)), "stride": 2}]
    assert json.loads((run / "eval.json").read_text()) == {"wbench": {"chunks": {"bg_clip_first": {"38": 0.9}}}}
    assert ev.score_and_write(run, ["wbench"], force=False, wbench=opts) is False         # kept
    assert ev.parse_chunks("5") == {5} and ev.parse_chunks(None) is None


def test_load_wbench(tmp_path):
    pytest.importorskip("pandas")
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from analysis.load import load_evals, load_wbench

    run = _run(tmp_path)
    (run / "eval.json").write_text(json.dumps({"wbench": {
        "chunks": {"bg_clip_first": {"0": 1.0, "1": 0.8}, "motion_smoothness": {"1": 0.99}},
        "video": {"background_consistency": 0.95}, "meta": {}}}))
    df = load_wbench(tmp_path)
    assert df.chunk.tolist() == [0, 1] and df.bg_clip_first.tolist() == [1.0, 0.8]
    assert np.isnan(df.motion_smoothness[0]) and df.motion_smoothness[1] == 0.99 and (df.policy == "full").all()
    evs = load_evals(tmp_path)
    assert evs["wbench.video.background_consistency"].tolist() == [0.95]
    assert not any(c.startswith("wbench.chunks") for c in evs.columns)


# ---------------------------------------------------------------- WBench's real models (CPU, tiny run)

def _have_wbench():
    if importlib.util.find_spec("torch") is None:
        return False
    import torch
    if not (torch.cuda.is_available() or os.environ.get("WBENCH_CPU_TEST") == "1"):
        return False
    if not all(importlib.util.find_spec(m) for m in ("torch", "clip", "pyiqa", "omegaconf", "easydict", "cv2")):
        return False
    w = wb.WEIGHTS_DIR
    return all((w / p).exists() for p in ("clip/ViT-B-32.pt", "clip/ViT-L-14.pt", "raft/raft-things.pth", "amt/amt-s.pth",
                                          "torch_hub/checkpoints/dinov2_vitb14_pretrain.pth")) and \
        (wb.WBENCH_ROOT / "third_party" / "RAFT" / "core" / "raft.py").exists()


@pytest.mark.skipif(not _have_wbench(), reason="needs the wm-wbench env, WBench tier-1 weights, its RAFT/AMT submodules, and a GPU "
                           "(or WBENCH_CPU_TEST=1)")
def test_real_models_rebuild_wbench_scores(tmp_path):
    """A 3-chunk, 33-frame synthetic run through score_run: per-chunk values for every metric, and the
    rebuilt whole-video scores equal WBench's own (features of one frame don't depend on the batch it is in, up to
    float error)."""
    import imageio

    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    run.mkdir()
    # A smooth pan over a random texture, so flow / interpolation are meaningful.
    tex = rng.integers(0, 256, (160, 400, 3), dtype=np.uint8)
    frames = [tex[16:144, 4 * i: 4 * i + 224] for i in range(33)]
    with imageio.get_writer(run / "video.mp4", fps=16, codec="libx264", quality=8) as w:
        for f in frames:
            w.append_data(f)
    (run / "trace.jsonl").write_text("".join(json.dumps({"chunk_idx": c, "frames_total": t}) + "\n"
                                             for c, t in enumerate([9, 21, 33])))
    r = wb.score_run(run)
    for m in ("background_consistency", "bg_clip_first", "subject_consistency", "imaging_quality", "aesthetic_quality",
              "temporal_flickering", "motion_smoothness", "dynamic_degree", "flow_top5"):
        assert set(r["chunks"][m]) <= {"0", "1", "2"} and "2" in r["chunks"][m], m
    for m, v in r["video_from_terms"].items():
        if v is not None:
            assert v == pytest.approx(r["video"][m], abs=2e-4), m
    again = wb.score_run(run)
    assert again["chunks"] == r["chunks"]                     # deterministic within a process
    assert (run / wb.TERMS_FILE).exists() and "terms" not in r
    assert wb.terms_to_chunks(wb.load_terms(run), [9, 21, 33]) == r["chunks"]
