import importlib.util
import json

import pytest
import yaml

from wmh.config import PROJECT_ROOT, RunSpec
from wmh.core.trace import ChunkRecord, TraceWriter

pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

spec = importlib.util.spec_from_file_location("make_figures", PROJECT_ROOT / "scripts" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _fake_run(root, policy, n_chunks, oom=False, mode="clean"):
    s = RunSpec("t", {"name": "lingbot"}, {"name": "w"}, {"name": policy}, 0, mode)
    d = root / s.run_id
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(s.to_dict()))
    (d / "meta.json").write_text(json.dumps({"gpu": "Fake GPU", "gpu_mem_bytes": 100 * 2**30}))
    with TraceWriter(d / "trace.jsonl", s.run_id) as tw:
        for i in range(n_chunks):
            attn = {}
            if mode == "instrumented":   # attention grows 80 ms/chunk, 1/5 of it in cache_update
                attn = dict(t_attn_ms=100.0 + 80 * i, phase_ms={"kv_alloc": 5.0},
                            extra={"attn_phase_ms": {"denoise": 80.0 + 64 * i, "cache_update": 20.0 + 16 * i}})
            tw.write(ChunkRecord(i, 9 + 12 * i, i, 10 * i, (i + 1) * 2**30, 0, 0, (i + 41) * 2**30,
                                 1000.0 + 100 * i, **attn))
    status = {"status": "oom", "oom_chunk": n_chunks} if oom else {"status": "complete"}
    (d / "status.json").write_text(json.dumps(status))
    (d / "DONE").touch()
    return d


def test_build_skip_and_rebuild(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "fig"
    entry = {"name": "rq1", "script": "rq1_scaling", "runs": str(runs), "out": str(out)}
    assert mf.build(entry) == "no runs"

    _fake_run(runs, "full", 6, oom=True)
    _fake_run(runs, "sink_window", 10)
    assert mf.build(entry) == "built (2 files)"
    assert (out / "lingbot_Fake_GPU.png").exists()
    m = json.loads((out / "manifest.json").read_text())
    assert m["files"] == ["summary.csv", "lingbot_Fake_GPU.png"] and len(m["runs"]) == 2
    assert mf.build(entry) == "up to date"

    unfinished = _fake_run(runs, "native", 3)
    (unfinished / "DONE").unlink()
    assert mf.build(entry) == "up to date"        # runs in progress are ignored

    (unfinished / "DONE").touch()
    assert mf.build(entry) == "built (2 files)"   # a newly finished run triggers a rebuild
    assert mf.build(entry, force=True) == "built (2 files)"


def test_stub_reports_not_implemented(tmp_path, monkeypatch):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    for name in mf.SHARED_CODE:
        (analysis / name).write_bytes((mf.ANALYSIS / name).read_bytes())
    (analysis / "stub_fig.py").write_text("def make(runs, out):\n    raise NotImplementedError\n")
    monkeypatch.setattr(mf, "ANALYSIS", analysis)
    monkeypatch.syspath_prepend(str(analysis))
    _fake_run(tmp_path / "runs", "full", 2)
    entry = {"name": "stub", "script": "stub_fig", "runs": str(tmp_path / "runs"), "out": str(tmp_path / "fig")}
    assert mf.build(entry) == "not implemented"


def _mass_run(root, workload, n_chunks, n_layers=4):
    """Instrumented capture run (rq3): sink 1 + window 3; past mass falls with age, layer 0 uniform."""
    s = RunSpec("t", {"name": "lingbot"}, {"name": workload}, {"name": "sink_window", "sink": 1, "window": 3}, 0,
                "instrumented")
    d = root / s.run_id
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(s.to_dict()))
    (d / "meta.json").write_text(json.dumps({"gpu": "Fake GPU"}))
    with TraceWriter(d / "trace.jsonl", s.run_id) as tw:
        for c in range(n_chunks):
            keys = sorted({0, *range(max(1, c - 3), c)}) + [c]
            w = {k: 2.0 ** -(c - k) if k < c else 1.0 for k in keys}
            lay = {str(k): [1 / len(keys)] + [w[k] / sum(w.values())] * (n_layers - 1) for k in keys}
            mean = {k: sum(v) / n_layers for k, v in lay.items()}
            tw.write(ChunkRecord(c, 12 * (c + 1), len(keys) - 1, 0, 0, 0, 0, 0, 1000.0,
                                 extra={"attn_mass": {"denoise": mean}, "attn_mass_layer": {"denoise": lay}}))
    (d / "status.json").write_text(json.dumps({"status": "complete"}))
    (d / "DONE").touch()


def test_rq3_attention_on_capture_runs(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "fig"
    for wl in ("wa", "wb"):
        _mass_run(runs, wl, 40)
    entry = {"name": "rq3", "script": "rq3_attention", "runs": str(runs), "out": str(out),
             "options": {"ref_runs": str(tmp_path / "none"), "ablation": str(tmp_path / "none.csv")}}
    assert mf.build(entry).startswith("built")
    for f in ("mass_age.png", "mass_layer_age.png", "concentration.png"):
        assert (out / f).exists()

    import pandas as pd
    summ = pd.read_csv(out / "mass_summary.csv").set_index("model").loc["lingbot"]
    assert summ.n_past == 4
    assert summ.self + summ.chunk0 + summ.previous + summ.other_past == pytest.approx(1)
    conc = pd.read_csv(out / "concentration.csv").set_index("model").loc["lingbot"]
    assert conc.k90_oracle <= conc.k90_sink_recent <= 4


def test_registry_entries_point_at_real_scripts():
    for e in yaml.safe_load((PROJECT_ROOT / "configs" / "figures.yaml").read_text())["figures"]:
        assert (PROJECT_ROOT / "analysis" / f"{e['script']}.py").exists(), e["name"]


def test_attention_figure_from_instrumented_runs(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "fig"
    _fake_run(runs, "native", 20, oom=True)
    _fake_run(runs, "native", 20, oom=True, mode="instrumented")
    entry = {"name": "rq1", "script": "rq1_scaling", "runs": str(runs), "out": str(out)}
    assert mf.build(entry) == "built (3 files)"
    assert (out / "lingbot_Fake_GPU_attention.png").exists()

    import pandas as pd
    summary = pd.read_csv(out / "summary.csv").set_index("mode")
    ins = summary.loc["instrumented"]
    assert ins.attn_ms_per_chunk == pytest.approx(80)
    assert ins.attn_cache_update_frac == pytest.approx(0.2)
    assert ins.attn_over_half_from_chunk == 14   # 100 + 80i >= 0.5 (1000 + 100i)  <=>  i >= 400/30
    assert pd.isna(summary.loc["clean"].attn_ms_per_chunk)


def _fake_rq2_run(root, workload, policy, lpips, n_chunks=12, oom=None, yaw_gain=None, control=None):
    """Clean run with eval.json scoring pairs (0, b), (a, a + 2) and (a, a + 5);
    lpips(first, gap) gives the score. With `control`, gap-5 pairs get two controls scoring
    `control` and every chunk a frame change of control / 10 (LPIPS) and `control` x 100 (MAE)."""
    s = RunSpec("rq2", {"name": "lingbot"}, {"name": workload}, policy, 0, "clean")
    d = root / s.run_id
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(s.to_dict()))
    (d / "meta.json").write_text(json.dumps({"gpu": "Fake GPU", "gpu_mem_bytes": 100 * 2**30}))
    last = oom or n_chunks
    window = policy.get("window", last)
    with TraceWriter(d / "trace.jsonl", s.run_id) as tw:
        for i in range(last):
            kv = min(i, window) + 1
            tw.write(ChunkRecord(i, 12 * (i + 1), kv, 10 * kv, kv * 2**30, 0, 0, (kv + 40) * 2**30,
                                 1000.0 + 100 * kv))
    pairs = [(0, b) for b in range(2, n_chunks)] + [(a, a + g) for g in (2, 5) for a in range(1, n_chunks - g)]
    scores = {f"{a}->{b}": lpips(a, b - a) for a, b in pairs if b < last}
    ev = {"revisit_lpips": scores}
    if control is not None:
        ev["revisit_control"] = {k: ({"0->5": control, "1->6": control} if b - a == 5 else {})
                                 for k in scores for a, b in [map(int, k.split("->"))]}
        ev["frame_change"] = {"lpips": {str(c): control / 10 for c in range(1, last)},
                              "mae": {str(c): control * 100 for c in range(1, last)}}
    if yaw_gain is not None:   # camera turns yaw_gain x 10 deg per chunk where 10 deg was commanded
        ends = [12 * (i + 1) - 1 for i in range(last)]
        frame_yaw = [yaw_gain * 10 * (f + 1) / 12 for f in range(12 * last)]
        ev["camera"] = {"chunk_end_frame": ends, "frame_yaw": frame_yaw, "frame_pitch": [0.0] * len(frame_yaw),
                        "cmd_yaw": [10.0 * (i + 1) for i in range(last)], "cmd_pitch": [0.0] * last,
                        "pair_offset_deg": {k: (0.0 if b - a == 2 else 9.0) for k in scores
                                            for a, b in [map(int, k.split("->"))]}}
    (d / "eval.json").write_text(json.dumps(ev))
    (d / "status.json").write_text(json.dumps({"status": "oom", "oom_chunk": oom} if oom else {"status": "complete"}))
    (d / "DONE").touch()


def test_rq2_pareto_figures_and_summary(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "fig"
    for wl in ("rq2_loop_1", "rq2_loop_2"):
        _fake_rq2_run(runs, wl, {"name": "full"}, lambda first, gap: 0.2, oom=8, yaw_gain=1.5, control=0.3)
        _fake_rq2_run(runs, wl, {"name": "sink_window", "sink": 1, "window": 2},
                      lambda first, gap: 0.2 if first == 0 or gap <= 2 else 0.5, control=0.6)
        _fake_rq2_run(runs, wl, {"name": "sink_window", "sink": 1, "window": 4},
                      lambda first, gap: 0.2 if first == 0 or gap <= 4 else 0.4, control=0.6)
    entry = {"name": "rq2", "script": "rq2_pareto", "runs": str(runs), "out": str(out)}
    assert mf.build(entry) == "built (4 files)"
    assert (out / "lingbot_Fake_GPU_gap.png").exists() and (out / "lingbot_Fake_GPU_pareto.png").exists()
    assert (out / "lingbot_Fake_GPU_camera.png").exists()

    import pandas as pd
    s = pd.read_csv(out / "summary.csv").set_index("policy")
    assert set(s.family) == {"rq2_loop"} and (s.workloads == 2).all()
    w2, full = s.loc["sink_window-sink1-window2"], s.loc["full"]
    assert full.oom_chunk == 8 and pd.isna(w2.oom_chunk)
    assert w2.peak_gib == pytest.approx(43) and w2.kv_gib == pytest.approx(3)
    # Chunk 0 is the sink, so (0, b) stays cached; (a, a + 5) with a >= 1 is evicted from window 2.
    assert w2.lpips_first_cached == pytest.approx(0.2) and w2.lpips_first_evicted == pytest.approx(0.5)
    # Matched: pairs `full` reached before its OOM (b < 8): 6 x (0, b), 5 x gap 2, 2 x gap 5.
    assert w2.lpips_matched == pytest.approx((11 * 0.2 + 2 * 0.5) / 13, abs=1e-4)
    assert w2.lpips_matched_minus_full == pytest.approx(2 * 0.3 / 13, abs=1e-4)
    assert full.lpips_matched == pytest.approx(0.2) and full.lpips_all == pytest.approx(0.2)
    # Camera (full only): 1.5x the command, so the error at chunk c is 5 (c + 1) deg; median over
    # chunks 0..7 is 22.5. Gap-2 pairs (6 of 13 before the OOM, incl. (0, 2)) line up.
    assert full.camera_err_median_deg == pytest.approx(22.5, abs=1e-3) and full.camera_err_last_deg == pytest.approx(40)
    assert full.pairs_aligned == 2 * 6 and full.aligned_frac == pytest.approx(6 / 13, abs=1e-4)
    assert pd.isna(w2.camera_err_median_deg) and pd.isna(w2.lpips_aligned)
    assert s.loc["sink_window-sink1-window4"].pairs == w2.pairs > full.pairs
    # Control: only gap-5 pairs have one, all the run reached: (0, 5) .. (6, 11) per scene, (0, 5) .. (2, 7)
    # for `full`. (0, 5) scores 0.2 (sink), the others 0.5 for window 2, 0.2 for full.
    assert w2.pairs_controlled == 2 * 7 and full.pairs_controlled == 2 * 3
    assert w2.lpips_control == pytest.approx(0.6) and full.lpips_control == pytest.approx(0.3)
    assert w2.lpips_controlled == pytest.approx(3.2 / 7, abs=1e-4)
    assert w2.revisit_minus_control == pytest.approx(3.2 / 7 - 0.6, abs=1e-4)
    assert full.revisit_minus_control == pytest.approx(-0.1, abs=1e-4)
    # Frame change over chunks 1..7, the ones `full` reached.
    assert w2.frame_change_lpips == pytest.approx(0.06) and full.frame_change_mae == pytest.approx(30)


def test_camera_bias_legs(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "fig"
    for wl, gains in (("cam_swing_5_left_m0", (0.5, 1.5)), ("cam_swing_5_right_m1", (0.5, 1.5))):
        s = RunSpec("cam_bias", {"name": "lingbot"}, {"name": wl}, {"name": "sink_window", "window": 8}, 0, "clean")
        d = runs / s.run_id
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(yaml.safe_dump(s.to_dict()))
        (d / "meta.json").write_text(json.dumps({"gpu": "Fake GPU"}))
        sign = -1 if "left" in wl else 1                 # first leg's direction
        cmd = [0.0] + [sign * 10.0 * i for i in (1, 2)] + [sign * 10.0]                     # out 2, back 1
        gen = [0.0] + [sign * 10.0 * i * (gains[0] if sign < 0 else gains[1]) for i in (1, 2)]
        gen.append(gen[-1] - sign * 10.0 * (gains[1] if sign < 0 else gains[0]))
        cam = {"chunk_end_frame": [0, 1, 2, 3], "frame_yaw": gen, "frame_pitch": [0.0] * 4,
               "cmd_yaw": cmd, "cmd_pitch": [0.0] * 4, "pair_offset_deg": {}}
        (d / "eval.json").write_text(json.dumps({"camera": cam}))
        (d / "DONE").touch()
    entry = {"name": "cam_bias", "script": "camera_bias", "runs": str(runs), "out": str(out)}
    assert mf.build(entry) == "built (3 files)"

    import pandas as pd
    legs = pd.read_csv(out / "legs.csv")
    assert len(legs) == 4 and set(legs.image) == {"original", "mirrored"}
    by_dir = legs.groupby("direction").gain.mean()
    assert by_dir["left"] == pytest.approx(0.5) and by_dir["right"] == pytest.approx(1.5)
    assert legs[legs.workload.str.contains("right")].direction.tolist() == ["right", "left"]


def test_camera_bias_pause(tmp_path):
    """Pause view: legs stay numbered 1..4 across still chunks, and pauses don't pool."""
    runs, out = tmp_path / "runs", tmp_path / "fig"
    for wl, pause in (("cam_swing_5_left_m0", 0), ("cam_pause2_5_left_m0", 2)):
        s = RunSpec("cam_bias_pause", {"name": "lingbot"}, {"name": wl}, {"name": "sink_window", "window": 1}, 0,
                    "clean")
        d = runs / s.run_id
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(yaml.safe_dump(s.to_dict()))
        (d / "meta.json").write_text(json.dumps({"gpu": "Fake GPU"}))
        cmd, gen, g = [0.0], [0.0], 1.0 if pause else 0.5   # left legs at gain 1 after a pause, else 0.5
        for leg, sign in enumerate((-1, 1, -1, 1)):
            for _ in range(pause if leg else 0):
                cmd.append(cmd[-1]), gen.append(gen[-1])
            for _ in range(2):
                cmd.append(cmd[-1] + sign * 10.0)
                gen.append(gen[-1] + sign * 10.0 * (1.0 if sign > 0 or leg == 0 else g))
        n = len(cmd)
        cam = {"chunk_end_frame": list(range(n)), "frame_yaw": gen, "frame_pitch": [0.0] * n,
               "cmd_yaw": cmd, "cmd_pitch": [0.0] * n, "pair_offset_deg": {}}
        (d / "eval.json").write_text(json.dumps({"camera": cam}))
        (d / "DONE").touch()
    entry = {"name": "cam_bias_pause", "script": "camera_bias", "runs": str(runs), "out": str(out)}
    assert mf.build(entry) == "built (4 files)"

    import pandas as pd
    bp = pd.read_csv(out / "by_pause.csv").set_index(["pause", "leg"])
    assert list(bp.loc[2].index) == [1, 2, 3, 4]
    assert bp.loc[(0, 3), "left_mean"] == pytest.approx(0.5) and bp.loc[(2, 3), "left_mean"] == pytest.approx(1.0)


def test_rq3_view_overlap_and_roles():
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
    import numpy as np
    import rq3_attention as A

    pts = A.sphere_points(5000)
    eye = np.eye(4)
    turned = eye.copy()
    turned[:3, :3] = A._rot(180, 0)
    half = eye.copy()
    half[:3, :3] = A._rot(45, 0)
    ov = A.fov_overlap(eye, np.stack([eye, half, turned]), pts)
    assert ov[0] == pytest.approx(1) and ov[2] == 0 and 0.3 < ov[1] < 0.7     # 90 deg FOV, 45 deg turn
    assert [A.hy_role(k, 10) for k in (-1, 0, 9, 7, 4, 10)] == \
        ["text", "chunk 0", "recent 1", "recent 3", "retrieved", "self"]
    # HY-World's commanded path: 4 latent poses per chunk, 3 deg per latent of yaw
    lat = A.hy_latent_poses([{"move": "none", "yaw": 0.0}] + [{"move": "none", "yaw": 7.2}] * 2)
    assert len(lat) == 12
    yaw = np.degrees(np.arctan2(lat[-1][0, 2], lat[-1][2, 2]))
    assert abs(yaw) == pytest.approx(24)
