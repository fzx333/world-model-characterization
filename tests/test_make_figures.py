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


def test_stub_reports_not_implemented(tmp_path):
    _fake_run(tmp_path / "runs", "full", 2)
    entry = {"name": "rq3", "script": "rq3_attention", "runs": str(tmp_path / "runs"),
             "out": str(tmp_path / "fig")}
    assert mf.build(entry) == "not implemented"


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
