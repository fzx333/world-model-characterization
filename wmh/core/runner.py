"""The model-agnostic generation loop.

For each chunk: apply the cache policy, generate, then record one trace row.
Warmup chunks are recorded like any other; analysis drops them.
"""

from __future__ import annotations

import logging
from pathlib import Path

from wmh.config import RunSpec, workload_path
from wmh.core import memory
from wmh.core.adapter import ModelAdapter
from wmh.core.attn_hooks import AttentionHooks
from wmh.core.media import VideoWriter, save_keyframes
from wmh.core.rundir import is_complete, mark_done, run_dir, write_config, write_meta
from wmh.core.timing import ChunkTimer
from wmh.core.trace import ChunkRecord, TraceWriter
from wmh.policies import build_policy
from wmh.workloads.schema import Workload

log = logging.getLogger(__name__)


def run_one(spec: RunSpec, adapter: ModelAdapter, force: bool = False) -> Path:
    """Run one spec with an already-loaded adapter. Returns the run directory."""
    out = run_dir(spec)
    if is_complete(out) and not force:
        log.info("skip (done): %s", spec.run_id)
        return out
    out.mkdir(parents=True, exist_ok=True)
    write_config(out, spec)
    write_meta(out)

    workload = Workload.load(workload_path(spec.workload_name))
    policy = build_policy(spec.policy)
    instrumented = spec.mode == "instrumented"

    adapter.reset(workload, spec.seed)
    timer = ChunkTimer(adapter.phases(), enabled_phases=instrumented)
    hooks = AttentionHooks(adapter.attention_modules(),
                           capture_mass=spec.options.get("capture_attn_mass", False)) if instrumented else None
    revisit_chunks = workload.revisit_chunks()
    frames_total = 0

    if hooks:
        hooks.install()
    try:
        with TraceWriter(out / "trace.jsonl", spec.run_id) as tw, \
             VideoWriter(out / "video.mp4", fps=spec.model.get("fps", 16)) as vw:
            for i, actions in enumerate(workload.chunk_actions):
                cached = adapter.cached_chunks()
                keep = policy.select(cached, i) if policy.external else [c.idx for c in cached]
                keep_set = set(keep)
                ctx = [c for c in cached if c.idx in keep_set]

                if hooks:
                    hooks.reset()
                memory.reset_peak()
                with timer.chunk():
                    if policy.external:
                        adapter.apply_policy(keep)
                    result = adapter.step(actions, timer)
                chunk_ms, phase_ms = timer.results()
                mem = memory.snapshot()
                frames_total += result.num_frames

                tw.write(ChunkRecord(
                    chunk_idx=i,
                    frames_total=frames_total,
                    ctx_chunks_attended=len(ctx),
                    ctx_tokens=sum(c.num_tokens for c in ctx),
                    kv_bytes=adapter.kv_cache_bytes(),
                    mem_alloc_bytes=mem.alloc_bytes,
                    mem_reserved_bytes=mem.reserved_bytes,
                    mem_peak_bytes=mem.peak_bytes,
                    t_chunk_ms=chunk_ms,
                    t_attn_ms=hooks.attn_ms() if hooks else None,
                    phase_ms=phase_ms,
                    extra={"attn_mass": hooks.attention_mass_by_chunk()}
                    if hooks and hooks.capture_mass else {},
                ))
                vw.append(result.frames)
                if i in revisit_chunks:
                    save_keyframes(out / "keyframes", i, result.frames)
    finally:
        if hooks:
            hooks.remove()

    mark_done(out)
    return out
