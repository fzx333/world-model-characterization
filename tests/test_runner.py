import dataclasses
import json

import pytest

from wmh.config import RunSpec
from wmh.core import runner
from wmh.core.adapter import ChunkMeta, ModelAdapter, StepOutput
from wmh.core.rundir import ended_in_oom, is_complete
from wmh.core.trace import read_trace
from wmh.policies.base import CachePolicy
from wmh.workloads.schema import Workload

N_CHUNKS = 5


class FakeAdapter(ModelAdapter):
    """Grows a fake cache by one chunk per step; raises `error` at chunk `fail_at`."""

    name = "fake"

    def __init__(self, fail_at=None, error=None):
        super().__init__({})
        self.fail_at, self.error = fail_at, error
        self.steps = 0

    def load(self):
        pass

    def reset(self, workload, seed):
        self._chunks = []

    def step(self, actions, timer):
        i = len(self._chunks)
        if i == self.fail_at:
            raise self.error
        self._chunks.append(ChunkMeta(idx=i, num_tokens=10, nbytes=100))
        self.steps += 1
        return StepOutput(frames=[], num_frames=4)

    def cached_chunks(self):
        return list(self._chunks)

    def apply_policy(self, keep):
        self._chunks = [c for c in self._chunks if c.idx in set(keep)]

    def kv_cache_bytes(self):
        return sum(c.nbytes for c in self._chunks)


class _NullVideo:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def append(self, frames):
        pass


@pytest.fixture
def spec(tmp_path, monkeypatch):
    w = Workload(name="w", source="test", init_image="img.png", prompt="p",
                 chunk_actions=[{"move": "forward", "yaw": 0.0, "pitch": 0.0}] * N_CHUNKS)
    w.save(tmp_path / "w.json")
    monkeypatch.setattr(runner, "workload_path", lambda name: tmp_path / f"{name}.json")
    monkeypatch.setattr(runner, "VideoWriter", _NullVideo)   # no imageio needed
    return RunSpec("t", {"name": "fake"}, {"name": "w"}, {"name": "full"}, 0, "clean",
                   output_root=str(tmp_path / "runs"))


def _status(out):
    with open(out / "status.json") as f:
        return json.load(f)


def test_complete_run(spec):
    out = runner.run_one(spec, FakeAdapter())
    assert len(read_trace(out / "trace.jsonl")) == N_CHUNKS
    assert _status(out) == {"status": "complete", "chunks_completed": N_CHUNKS}
    assert is_complete(out)


def test_max_chunks_stops_the_session_early(spec):
    out = runner.run_one(dataclasses.replace(spec, options={"max_chunks": 3}), FakeAdapter())
    assert [r["chunk_idx"] for r in read_trace(out / "trace.jsonl")] == [0, 1, 2]
    assert _status(out) == {"status": "complete", "chunks_completed": 3, "max_chunks": 3} and is_complete(out)
    out = runner.run_one(dataclasses.replace(spec, seed=1, options={"max_chunks": 99}), FakeAdapter())
    assert _status(out) == {"status": "complete", "chunks_completed": N_CHUNKS}


def test_oom_is_recorded_and_run_is_done(spec):
    oom = RuntimeError("CUDA out of memory. Tried to allocate 3.46 GiB\nmore detail")
    out = runner.run_one(spec, FakeAdapter(fail_at=3, error=oom))
    assert [r["chunk_idx"] for r in read_trace(out / "trace.jsonl")] == [0, 1, 2]
    st = _status(out)
    assert st["status"] == "oom" and st["oom_chunk"] == 3 and st["chunks_completed"] == 3
    assert st["kv_bytes_before"] == 300 and st["ctx_chunks_attended"] == 3
    assert st["error"] == "CUDA out of memory. Tried to allocate 3.46 GiB"
    assert is_complete(out) and ended_in_oom(out)

    again = FakeAdapter()
    runner.run_one(spec, again)   # DONE: a resubmitted array task skips it
    assert again.steps == 0


def test_other_errors_still_raise(spec):
    with pytest.raises(ValueError):
        runner.run_one(spec, FakeAdapter(fail_at=2, error=ValueError("bug")))
    out = runner.run_dir(spec)
    assert not is_complete(out) and not (out / "status.json").exists()


class _FakeAttention:
    def __init__(self):
        self.calls = 0
        self._wmh_attention = self._kernel

    def _kernel(self):
        self.calls += 1


class AttendingAdapter(FakeAdapter):
    """Calls its attention module once per phase, like a real adapter's forward."""

    def __init__(self):
        super().__init__()
        self.attn = _FakeAttention()

    def attention_modules(self):
        return [self.attn]

    def step(self, actions, timer):
        for p in ("denoise", "cache_update"):
            with timer.phase(p):
                self.attn._wmh_attention()
        return super().step(actions, timer)


def test_instrumented_run_records_attention(spec):
    spec = dataclasses.replace(spec, mode="instrumented")
    adapter = AttendingAdapter()
    out = runner.run_one(spec, adapter)
    rows = read_trace(out / "trace.jsonl")
    assert adapter.attn.calls == 2 * N_CHUNKS
    for r in rows:
        assert r["t_attn_ms"] is not None and r["t_attn_ms"] <= r["t_chunk_ms"]
        assert set(r["extra"]["attn_phase_ms"]) == {"denoise", "cache_update"}
    assert "_wmh_attention" in vars(adapter.attn) and adapter.attn._wmh_attention == adapter.attn._kernel


def test_clean_run_has_no_attention_timing(spec):
    out = runner.run_one(spec, AttendingAdapter())
    for r in read_trace(out / "trace.jsonl"):
        assert r["t_attn_ms"] is None and not {"attn_phase_ms", "attn_mass"} & set(r["extra"])


def test_evicting_policy_records_kept_chunks(spec):
    spec = dataclasses.replace(spec, policy={"name": "sink_window", "sink": 1, "window": 1})
    rows = read_trace(runner.run_one(spec, FakeAdapter()) / "trace.jsonl")
    assert [r["extra"]["ctx_chunks"] for r in rows[:4]] == [[], [0], [0, 1], [0, 2]]


class OffloadingAdapter(FakeAdapter):
    """Evicted chunks go to a fake host store and can be restored."""

    def reset(self, workload, seed):
        super().reset(workload, seed)
        self.host, self.offload = {}, False

    def enable_offload(self):
        self.offload = True

    def step(self, actions, timer):   # chunk idx = session index (FakeAdapter uses the cache length)
        self._chunks.append(ChunkMeta(idx=self.steps, num_tokens=10, nbytes=100))
        self.steps += 1
        return StepOutput(frames=[], num_frames=4)

    def offloaded_chunks(self):
        resident = {c.idx for c in self._chunks}
        return [c for i, c in sorted(self.host.items()) if i not in resident]

    def host_kv_bytes(self):
        return sum(c.nbytes for c in self.host.values())

    def apply_policy(self, keep):
        keep = set(keep)
        if self.offload:
            self.host.update({c.idx: c for c in self._chunks if c.idx not in keep})
            back = [self.host[i] for i in keep if i in self.host]
            self._chunks = sorted({c.idx: c for c in self._chunks + back}.values(), key=lambda c: c.idx)
        super().apply_policy(keep)


class Alternate(CachePolicy):
    """Keeps the previous chunk plus chunk 0 before odd chunks, chunk 1 before even ones."""

    name = "alternate"

    def select(self, cached, step):
        want = {step - 1, 0 if step % 2 else 1}
        return [c.idx for c in cached if c.idx in want]


def test_readmit_restores_offloaded_chunks(spec, monkeypatch):
    pol = Alternate()
    pol.readmit = True
    monkeypatch.setattr(runner, "build_policy", lambda cfg: pol)
    a = OffloadingAdapter()
    rows = read_trace(runner.run_one(spec, a) / "trace.jsonl")
    assert a.offload
    assert [r["extra"]["ctx_chunks"] for r in rows] == [[], [0], [1], [0, 2], [1, 3]]
    assert [r["extra"]["readmitted"] for r in rows] == [[], [], [], [0], [1]]
    assert [r["ctx_chunks_attended"] for r in rows] == [0, 1, 1, 2, 2]
    assert [r["extra"]["host_kv_bytes"] for r in rows] == [0, 0, 100, 200, 300]
    assert all("kv_swap" in r["phase_ms"] and r["extra"]["host_rss_bytes"] >= 0 for r in rows)


def test_irreversible_runs_are_unchanged(spec):
    spec = dataclasses.replace(spec, policy={"name": "sink_window", "sink": 1, "window": 1})
    a = OffloadingAdapter()
    rows = read_trace(runner.run_one(spec, a) / "trace.jsonl")
    assert not a.offload and not a.host
    assert all(r["phase_ms"] == {} and "readmitted" not in r["extra"] for r in rows)


class RetrievingAdapter(FakeAdapter):
    """Chooses its context inside step() (like HY-World): chunk i attends to chunks 0 and i - 1."""

    def reset(self, workload, seed):
        super().reset(workload, seed)
        self._ctx = []

    def step(self, actions, timer):
        i = self.steps
        self._ctx = [ChunkMeta(idx=j, num_tokens=10, nbytes=100) for j in sorted({0, i - 1}) if 0 <= j < i]
        out = super().step(actions, timer)
        out.ctx = list(self._ctx)
        return out

    def cached_chunks(self):
        return list(self._ctx)   # before step i: chunk i - 1's context


def test_step_reported_context_is_recorded(spec):
    out = runner.run_one(spec, RetrievingAdapter())
    rows = read_trace(out / "trace.jsonl")
    assert [r["ctx_chunks_attended"] for r in rows] == [0, 1, 2, 2, 2]
    assert [r["ctx_tokens"] for r in rows] == [0, 10, 20, 20, 20]
    assert [r["extra"]["ctx_chunks"] for r in rows] == [[], [0], [0, 1], [0, 2], [0, 3]]


class ContextInStepAdapter(FakeAdapter):
    """Chooses its context inside step(), like HY-World: gets the policy, never apply_policy."""

    context_in_step = True

    def set_context_policy(self, policy):
        self.policy = policy

    def apply_policy(self, keep):
        raise AssertionError("apply_policy called on a context_in_step adapter")


@pytest.mark.parametrize("policy, external", [({"name": "native"}, False),
                                              ({"name": "ctx_sources", "retrieved": 0}, True)])
def test_context_in_step_adapter_gets_the_policy(spec, policy, external):
    a = ContextInStepAdapter()
    runner.run_one(dataclasses.replace(spec, policy=policy), a)
    assert a.steps == N_CHUNKS
    assert (a.policy is not None) == external
    if external:
        assert a.policy.sources == {"sink", "recent"}
