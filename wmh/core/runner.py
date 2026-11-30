"""The model-agnostic generation loop.

For each chunk: apply the cache policy, generate, then record one trace row.
Warmup chunks are recorded like any other; analysis drops them.

A CUDA OOM ends the session cleanly: the trace keeps the chunks that fit,
status.json records the chunk that didn't, and the run is still marked DONE.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path

from wmh.config import RunSpec, workload_path
from wmh.core import memory
from wmh.core.adapter import ModelAdapter
from wmh.core.attn_hooks import AttentionHooks
from wmh.core.media import VideoWriter, save_keyframes
from wmh.core.rundir import is_complete, mark_done, run_dir, write_config, write_meta, write_status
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
    policy.reset(workload, spec.seed)
    # Adapters that pick their context in step() apply the policy there, to their own candidates.
    evict = policy.external and not adapter.context_in_step
    if adapter.context_in_step:
        adapter.set_context_policy(policy if policy.external else None)
    # Re-admission: evicted chunks go to host memory and stay candidates; apply_policy is timed as
    # `kv_swap` (also in clean runs: two CUDA events, no extra sync).
    readmit = evict and policy.readmit
    if readmit:
        adapter.enable_offload()
    timer = ChunkTimer(adapter.phases(), enabled_phases=instrumented)
    hooks = _make_hooks(adapter, timer, spec.options) if instrumented else None
    revisit_chunks = workload.revisit_chunks()
    frames_total = 0
    # `max_chunks` (experiment entry): run only the first n chunks of the session. reset() still sees the whole
    # workload, so the noise and the camera path are those of the full-length session.
    n_chunks = min(spec.options.get("max_chunks") or workload.num_chunks, workload.num_chunks)
    status = {"status": "complete", "chunks_completed": n_chunks}
    if n_chunks < workload.num_chunks:
        status["max_chunks"] = n_chunks

    if hooks:
        hooks.install()
    try:
        with TraceWriter(out / "trace.jsonl", spec.run_id) as tw, \
             VideoWriter(out / "video.mp4", fps=spec.model.get("fps", 16)) as vw:
            for i, actions in enumerate(workload.chunk_actions[:n_chunks]):
                cached = adapter.cached_chunks()
                cands = sorted(cached + adapter.offloaded_chunks(), key=lambda c: c.idx) if readmit else cached
                keep = policy.select(cands, i) if evict else [c.idx for c in cached]
                keep_set = set(keep)
                ctx = [c for c in cands if c.idx in keep_set]

                if hooks:
                    hooks.reset()
                memory.reset_peak()
                kv_before = adapter.kv_cache_bytes()
                try:
                    with timer.chunk():
                        if evict:
                            with timer.phase("kv_swap", always=True) if readmit else nullcontext():
                                adapter.apply_policy(keep)
                        result = adapter.step(actions, timer)
                except Exception as e:
                    if not memory.is_oom(e):
                        raise
                    mem = memory.snapshot()
                    status = {
                        "status": "oom",
                        "chunks_completed": i,
                        "oom_chunk": i,
                        "kv_bytes_before": kv_before,
                        "ctx_chunks_attended": len(ctx),
                        "ctx_tokens": sum(c.num_tokens for c in ctx),
                        "mem_peak_bytes": mem.peak_bytes,
                        "mem_reserved_bytes": mem.reserved_bytes,
                        "error": str(e).splitlines()[0][:500] if str(e) else type(e).__name__,
                    }
                    break
                chunk_ms, phase_ms = timer.results()
                mem = memory.snapshot()
                frames_total += result.num_frames
                extra = _attn_extra(hooks)
                if evict:   # which chunks the policy kept, not only how many
                    extra["ctx_chunks"] = list(keep)
                if readmit:
                    resident = {c.idx for c in cached}
                    extra["readmitted"] = [j for j in keep if j not in resident]   # restored from host
                if readmit or adapter.host_kv_bytes():   # the latter: LingBot `host_kv` (stage 22)
                    extra["host_kv_bytes"] = adapter.host_kv_bytes()
                    extra["host_rss_bytes"] = memory.host_rss_bytes()
                if result.ctx is not None:   # context chosen inside step() (retrieval)
                    ctx = result.ctx
                    extra["ctx_chunks"] = [c.idx for c in ctx]   # which chunks, not only how many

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
                    extra=extra,
                ))
                vw.append(result.frames)
                if i in revisit_chunks:
                    save_keyframes(out / "keyframes", i, result.frames)
    finally:
        if hooks:
            hooks.remove()

    if status["status"] == "oom":
        log.warning("OOM at chunk %d (kv %.1f GiB before it): %s", status["oom_chunk"],
                    status["kv_bytes_before"] / 2**30, spec.run_id)
        memory.free_cached()   # the next spec in this process reuses the GPU; reset() frees the KV
    write_status(out, status)
    mark_done(out)
    return out


def _make_hooks(adapter: ModelAdapter, timer: ChunkTimer, options: dict) -> AttentionHooks:
    """Attention timing, plus attention-mass capture with `options.capture_attn_mass` (RQ3):
    `attn_mass_heads` (int or "all"), `attn_mass_queries` (per call), `attn_mass_verify`."""
    capture = bool(options.get("capture_attn_mass", False))
    mass_options = {"heads": options.get("attn_mass_heads", 8),
                    "queries": options.get("attn_mass_queries", 64),
                    "verify": bool(options.get("attn_mass_verify", False))}
    return AttentionHooks(adapter.attention_modules(), timer, capture_mass=capture,
                          key_layout=adapter.attention_key_layout if adapter.has_key_layout else None,
                          mass_options=mass_options)


def _attn_extra(hooks: AttentionHooks | None) -> dict:
    if hooks is None:
        return {}
    extra = {"attn_phase_ms": hooks.attn_ms_by_phase()}
    if hooks.capture_mass:
        mass = hooks.attention_mass_by_chunk()
        extra["attn_mass"] = mass.get("mean", {})            # {phase: {label: mass}}
        extra["attn_mass_layer"] = mass.get("by_layer", {})  # {phase: {label: [mass per layer]}}
        if "verify_err" in mass:
            extra["attn_mass_verify_err"] = mass["verify_err"]
    return extra
