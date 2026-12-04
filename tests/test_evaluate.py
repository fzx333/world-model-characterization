import importlib.util
import json

from wmh.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("evaluate", PROJECT_ROOT / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_force_recomputes_only_selected_scorers(tmp_path, monkeypatch):
    (tmp_path / "eval.json").write_text(json.dumps({"revisit_lpips": {"0->2": 0.3}, "camera": {"old": 1}}))
    monkeypatch.setattr(ev, "evaluate", lambda run, scorers, done, ref=None, wbench=None: {**done, "camera": done.get("camera", {"new": 1})})
    assert ev.score_and_write(tmp_path, ["camera"], force=False) is False      # already scored
    assert ev.score_and_write(tmp_path, ["camera"], force=True) is True
    assert json.loads((tmp_path / "eval.json").read_text()) == {"revisit_lpips": {"0->2": 0.3}, "camera": {"new": 1}}


def test_control_pairs_same_gap_not_revisit_nearest_in_time():
    from wmh.eval.revisit import control_pairs

    revisits = [(1, 5), (2, 6), (0, 3)]
    ctl = control_pairs(revisits, set(range(10)) - {9}, n_control=3)
    assert set(ctl) == {(1, 5), (2, 6), (0, 3)}
    for (a, b), ps in ctl.items():
        assert len(ps) == 3 and len(set(ps)) == 3
        assert all(d - c == b - a and (c, d) not in revisits and d <= 8 for c, d in ps)
    # Nearest in time to the revisit, earlier first on ties; (2, 6) is a revisit, so (1, 5) skips it.
    assert ctl[1, 5] == [(0, 4), (3, 7), (4, 8)]
    assert ctl[2, 6] == [(3, 7), (0, 4), (4, 8)]
    # Within max_shift chunks only.
    assert control_pairs([(0, 3)], set(range(20)), max_shift=2) == {(0, 3): [(1, 4), (2, 5)]}
    # Pairs whose keyframes are missing are skipped; a gap with no non-revisit pair gets [].
    assert control_pairs([(0, 2), (1, 3)], {0, 1, 2, 3}) == {(0, 2): [], (1, 3): []}
    assert control_pairs([(0, 2)], {0, 1}) == {}


def test_control_pairs_skip_near_place():
    import numpy as np

    from wmh.eval.revisit import control_pairs
    from wmh.workloads.builders import chunk_end_poses, pose_revisit_pairs

    # Pitch up 4 chunks and back down at 3.6 deg/chunk (chunk-end pitch 0, 3.6, ..., 14.4, ..., 0).
    # Revisit (2, 6); its shift-1 neighbours (1, 5) and (3, 7) are only 7.2 deg apart, i.e. near
    # the same place, so with poses the controls are the shift-2 pairs, 14.4 deg apart.
    up, down = {"move": [0, 0], "yaw": 0.0, "pitch": 3.6}, {"move": [0, 0], "yaw": 0.0, "pitch": -3.6}
    actions = [{"move": [0, 0], "yaw": 0.0, "pitch": 0.0}] + ([up] * 4 + [down] * 4) * 2
    poses = chunk_end_poses(actions)
    revisits = pose_revisit_pairs(poses)
    available = set(range(len(actions)))
    assert (2, 6) in revisits
    assert control_pairs(revisits, available)[2, 6][:2] == [(1, 5), (3, 7)]
    near = control_pairs(revisits, available, poses.reshape(len(poses), -1))[2, 6]
    assert near[:2] == [(0, 4), (4, 8)]
    for c, d in near:
        rel = poses[c, :3, :3].T @ poses[d, :3, :3]
        assert np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))) >= 10


def test_revisit_reruns_when_control_missing(tmp_path, monkeypatch):
    import wmh.eval.revisit as rv

    run = tmp_path
    (run / "config.yaml").write_text("workload: {name: w}\nmodel: {name: m}\n")
    (run / "eval.json").write_text(json.dumps({"revisit_lpips": {"0->2": 0.3}}))

    class W:
        revisit_pairs, meta, chunk_actions, poses = [(0, 2)], {}, [], None
    monkeypatch.setattr(ev, "workload_path", lambda name: name)
    monkeypatch.setattr(ev.Workload, "load", staticmethod(lambda p: W))
    monkeypatch.setattr(rv, "score_run", lambda r, p, poses: {"revisit_lpips": {"0->2": 0.3}, "revisit_control": {"0->2": {}},
                                                       "frame_change": {"lpips": {}, "mae": {}}})
    assert ev.score_and_write(run, ["revisit"], force=False) is True
    assert set(json.loads((run / "eval.json").read_text())) == {"revisit_lpips", "revisit_control", "frame_change"}
    assert ev.score_and_write(run, ["revisit"], force=False) is False


def _fake_run(root, model, wl, tag, seed=0):
    d = root / model / wl / tag / f"clean-seed{seed}"
    (d / "keyframes").mkdir(parents=True)
    (d / "DONE").touch()
    (d / "config.yaml").write_text(f"workload: {{name: {wl}}}\nmodel: {{name: {model}}}\nseed: {seed}\n")
    return d


def test_fidelity_reference_and_rerun(tmp_path, monkeypatch):
    import wmh.eval.fidelity as fd

    ref = _fake_run(tmp_path / "rq2", "lingbot", "w", "sink_window-sink1-window32")
    run = _fake_run(tmp_path / "rq3", "lingbot", "w", "view_overlap-k4")
    assert fd.reference_run(run, "lingbot", "w", 0, tmp_path / "rq2") == ref
    assert fd.reference_run(ref, "lingbot", "w", 0, tmp_path / "rq2") is None          # not against itself
    assert fd.reference_run(run, "hyworld", "w", 0, tmp_path / "rq2") is None          # no reference policy
    assert fd.reference_run(run, "lingbot", "w", 0, tmp_path / "rq2", ref_seed=1) is None  # not run

    class W:
        revisit_pairs, meta, chunk_actions, poses = [], {}, [], None
    monkeypatch.setattr(ev, "workload_path", lambda name: name)
    monkeypatch.setattr(ev.Workload, "load", staticmethod(lambda p: W))
    calls = []
    monkeypatch.setattr(fd, "score_run", lambda r, rr: calls.append(rr) or {"lpips": {"0": 0.0}, "psnr": {"0": 99.0}})
    opts = {"root": tmp_path / "rq2", "policy": fd.REF_POLICY, "seed": None}
    assert ev.score_and_write(run, ["fidelity"], force=False, ref=opts) is True
    assert ev.score_and_write(run, ["fidelity"], force=False, ref=opts) is False      # same reference: kept
    key = "rq2/lingbot/w/sink_window-sink1-window32/clean-seed0"
    assert list(json.loads((run / "eval.json").read_text())["fidelity"]) == [key] and calls == [ref]


def test_fidelity_ref_seed_offset(tmp_path, monkeypatch):
    """RQ3 stage 26: the reference is the same scene's session with the run's own seed plus an offset."""
    import wmh.eval.fidelity as fd

    ref = _fake_run(tmp_path / "rq3_lingbot61", "lingbot", "w", "full", seed=3)
    run = _fake_run(tmp_path / "rq3_lingbot61_held", "lingbot", "w", "full", seed=43)
    other = _fake_run(tmp_path / "rq3_lingbot61_held", "lingbot", "w", "full", seed=83)   # its seed - 40 isn't in the root

    class W:
        revisit_pairs, meta, chunk_actions, poses = [], {}, [], None
    monkeypatch.setattr(ev, "workload_path", lambda name: name)
    monkeypatch.setattr(ev.Workload, "load", staticmethod(lambda p: W))
    calls = []
    monkeypatch.setattr(fd, "score_run", lambda r, rr: calls.append(rr) or {"lpips": {"0": 0.5}, "psnr": {"0": 20.0}})
    for d, s in ((run, 43), (other, 83)):
        (d / "config.yaml").write_text(f"workload: {{name: w}}\nmodel: {{name: lingbot}}\nseed: {s}\n")
    opts = {"root": tmp_path / "rq3_lingbot61", "policy": {"lingbot": "full"}, "seed": None, "seed_offset": -40}
    assert ev.score_and_write(run, ["fidelity"], force=False, ref=opts) is True
    assert ev.score_and_write(other, ["fidelity"], force=False, ref=opts) is False
    assert calls == [ref]
    assert list(json.loads((run / "eval.json").read_text())["fidelity"]) == ["rq3_lingbot61/lingbot/w/full/clean-seed3"]


def test_fidelity_score_identical_frames(tmp_path):
    import numpy as np
    import pytest
    pytest.importorskip("lpips")
    import imageio.v3 as iio
    from wmh.core.media import keyframe_path
    from wmh.eval.fidelity import score_run

    a = _fake_run(tmp_path / "a", "m", "w", "p")
    b = _fake_run(tmp_path / "b", "m", "w", "p")
    rng = np.random.default_rng(0)
    for c in range(3):
        img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        iio.imwrite(keyframe_path(a / "keyframes", c), img)
        iio.imwrite(keyframe_path(b / "keyframes", c), img if c < 2 else 255 - img)
    out = score_run(a, b)
    assert out["lpips"]["0"] < 1e-6 and out["psnr"]["0"] == float("inf") and out["lpips"]["2"] > 0.1


def test_select_runs_globs_and_session_shards(tmp_path):
    for model, wl, pol, seed in [(m, w, p, s) for m in ("lingbot", "matrixgame") for w in ("a", "b", "c")
                                 for p in ("full", "sw4") for s in (0, 1)] + [("lingbot", "a", "full", "x")]:
        d = tmp_path / model / wl / pol / (f"clean-seed{seed}" if seed != "x" else "instrumented-seed0")
        d.mkdir(parents=True)
        (d / "DONE").touch()
    assert len(ev.select_runs(tmp_path, [], None, False)) == 24
    assert len(ev.select_runs(tmp_path, [], None, True)) == 25
    sel = ev.select_runs(tmp_path, ["lingbot/*/sw4/*", "matrixgame/a/full/clean-seed0/"], None, False)
    assert len(sel) == 7 and all(r.parent.name == "sw4" or r.parts[-4:-2] == ("matrixgame", "a") for r in sel)
    shards = [ev.select_runs(tmp_path, [], f"{i}/5", False) for i in range(5)]
    assert sorted(r for s in shards for r in s) == ev.select_runs(tmp_path, [], None, False)   # a partition
    for s in shards:        # both arms of a session in the same shard
        keys = {ev.session_key(r) for r in s}
        assert len(s) == 2 * len(keys)
