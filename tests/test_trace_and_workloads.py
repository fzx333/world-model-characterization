from wmh.core.trace import ChunkRecord, TraceWriter, read_trace
from wmh.workloads.builders import repeat
from wmh.workloads.schema import Workload


def _base():
    return Workload(name="case", source="wbench:case", init_image="img.png", prompt="p",
                    chunk_actions=[{"move": "forward", "yaw": 0.0, "pitch": 0.0},
                                   {"move": "none", "yaw": 15.0, "pitch": 0.0}])


def test_trace_roundtrip(tmp_path):
    rec = ChunkRecord(chunk_idx=0, frames_total=16, ctx_chunks_attended=1, ctx_tokens=100,
                      kv_bytes=1, mem_alloc_bytes=2, mem_reserved_bytes=3, mem_peak_bytes=4,
                      t_chunk_ms=5.0, phase_ms={"denoise": 4.0})
    with TraceWriter(tmp_path / "trace.jsonl", "run") as tw:
        tw.write(rec)
        tw.write(rec)
    rows = read_trace(tmp_path / "trace.jsonl")
    assert len(rows) == 2 and rows[0]["run_id"] == "run" and rows[0]["phase_ms"]["denoise"] == 4.0


def test_workload_roundtrip(tmp_path):
    w = _base()
    w.revisit_pairs = [(1, 5)]
    w.save(tmp_path / "w.json")
    assert Workload.load(tmp_path / "w.json") == w


def test_repeat():
    w = repeat(_base(), 5)
    assert w.num_chunks == 5
    assert [a["move"] for a in w.chunk_actions] == ["forward", "none", "forward", "none", "forward"]
